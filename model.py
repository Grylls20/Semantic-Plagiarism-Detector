"""
model.py — Siamese Architecture + Contrastive Losses
======================================================
Combines all model logic into one file:
  • ProjectionHead  : 768-d → 128-d L2-normalised embedding
  • GraphCodeBERTEncoder : wraps microsoft/graphcodebert-base
  • SiamesePlagiarismDetector : shared-weight Siamese network
  • SupConLoss  : Supervised Contrastive Loss (Khosla et al., NeurIPS 2020)
  • PairwiseContrastiveLoss : Contrastive loss for explicit pair labels
  • NTXentLoss  : NT-Xent / SimCLR-style loss for augmented pairs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


# ---------------------------------------------------------------------------
# MLP Projection Head
# ---------------------------------------------------------------------------

class ProjectionHead(nn.Module):
    """
    Maps the 768-d [CLS] token to a 128-d L2-normalized embedding.

    Architecture:
        Linear(768 → 512) → BatchNorm → GELU → Dropout
        Linear(512 → 256) → BatchNorm → GELU → Dropout
        Linear(256 → 128) → L2-Normalize
    """

    def __init__(
        self,
        inputDim: int = 768,
        hiddenDim: int = 512,
        midDim: int = 256,
        outputDim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(inputDim, hiddenDim),
            nn.BatchNorm1d(hiddenDim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hiddenDim, midDim),
            nn.BatchNorm1d(midDim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(midDim, outputDim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        return F.normalize(z, p=2, dim=-1)   # L2 normalisation


# ---------------------------------------------------------------------------
# GraphCodeBERT Encoder
# ---------------------------------------------------------------------------

class GraphCodeBERTEncoder(nn.Module):
    """
    Wraps microsoft/graphcodebert-base.
    Returns the [CLS] token (index 0) of the last hidden state.
    """

    def __init__(self, modelName: str = "microsoft/graphcodebert-base", freezeLayers: int = 0):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(modelName)

        if freezeLayers > 0:
            for i, layer in enumerate(self.encoder.encoder.layer):
                if i < freezeLayers:
                    for param in layer.parameters():
                        param.requires_grad = False

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0, :]   # [CLS] token → [B, 768]


# ---------------------------------------------------------------------------
# Siamese Network
# ---------------------------------------------------------------------------

class SiamesePlagiarismDetector(nn.Module):
    """
    Full Siamese network for semantic plagiarism detection.
    Both branches share the SAME GraphCodeBERT encoder + projection head.

    Forward returns zA, zB – L2-normalised 128-d embeddings.
    """

    def __init__(
        self,
        modelName: str = "microsoft/graphcodebert-base",
        projectionDim: int = 128,
        hiddenDim: int = 512,
        midDim: int = 256,
        dropout: float = 0.1,
        freezeLayers: int = 0,
    ):
        super().__init__()
        self.encoder = GraphCodeBERTEncoder(modelName, freezeLayers)
        self.projector = ProjectionHead(
            inputDim=768,
            hiddenDim=hiddenDim,
            midDim=midDim,
            outputDim=projectionDim,
            dropout=dropout,
        )

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Encode a single branch; returns [B, 128] L2-norm embedding."""
        return self.projector(self.encoder(input_ids, attention_mask))

    def forward(
        self,
        inputIdsA: torch.Tensor,
        attentionMaskA: torch.Tensor,
        inputIdsB: torch.Tensor,
        attentionMaskB: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zA = self.encode(inputIdsA, attentionMaskA)
        zB = self.encode(inputIdsB, attentionMaskB)
        return zA, zB

    def cosineSimilarity(self, zA: torch.Tensor, zB: torch.Tensor) -> torch.Tensor:
        """Pair-wise cosine similarity (L2-normed → zA · zB)."""
        return (zA * zB).sum(dim=-1)   # [B]

    def numTrainableParams(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Supervised Contrastive Loss (SupCon)
# ---------------------------------------------------------------------------

class SupConLoss(nn.Module):
    """
    Supervised Contrastive Loss (Khosla et al., NeurIPS 2020).
    https://arxiv.org/abs/2004.11362

    L = -1/N * Σ_i [ 1/|P(i)| * Σ_{p∈P(i)} log( exp(z_i·z_p/τ) / Σ_{a∈A(i)} exp(z_i·zA/τ) ) ]
    """

    def __init__(self, temperature: float = 0.07, baseTemperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        self.baseTemperature = baseTemperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        device = features.device
        N = features.shape[0]
        if N < 2:
            raise ValueError("Batch size must be >= 2 for contrastive loss.")

        simMatrix = torch.matmul(features, features.T) / self.temperature

        labels = labels.contiguous().view(-1, 1)
        posMask = torch.eq(labels, labels.T).float().to(device)
        selfMask = torch.eye(N, dtype=torch.float32, device=device)
        posMask = posMask - selfMask

        simMatrix = simMatrix - selfMask * 1e9
        logProb = simMatrix - torch.logsumexp(simMatrix, dim=1, keepdim=True)

        meanLogProbPos = (posMask * logProb).sum(dim=1) / (posMask.sum(dim=1) + 1e-8)
        loss = -(self.temperature / self.baseTemperature) * meanLogProbPos
        return loss.mean()


# ---------------------------------------------------------------------------
# Pairwise Contrastive Loss
# ---------------------------------------------------------------------------

class PairwiseContrastiveLoss(nn.Module):
    """
    L = y * d^2 + (1-y) * max(0, margin - d)^2
    where d = ||zA - zB||_2
    """

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, zA: torch.Tensor, zB: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        d = F.pairwise_distance(zA, zB, p=2)
        posLoss = labels.float() * d.pow(2)
        negLoss = (1 - labels.float()) * F.relu(self.margin - d).pow(2)
        return (posLoss + negLoss).mean()


# ---------------------------------------------------------------------------
# NT-Xent Loss (SimCLR-style)
# ---------------------------------------------------------------------------

class NTXentLoss(nn.Module):
    """
    NT-Xent loss for self-supervised contrastive learning on augmented pairs.
    Positive of z_i is its twin z_{i+N}; all other 2(N-1) are negatives.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, zA: torch.Tensor, zB: torch.Tensor) -> torch.Tensor:
        N = zA.shape[0]
        z = torch.cat([zA, zB], dim=0)
        sim = torch.matmul(z, z.T) / self.temperature

        labels = torch.cat([torch.arange(N, 2 * N), torch.arange(N)]).to(z.device)
        mask = torch.eye(2 * N, dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(mask, -1e9)

        return F.cross_entropy(sim, labels)
