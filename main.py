"""
main.py — Training & Evaluation Entry Point
=============================================
Combines training loop (train.py) and evaluation pipeline (evaluate.py).

Usage:
    # Train
    python main.py train --epochs 20 --batch_size 16 --lr 2e-5

    # Evaluate
    python main.py evaluate --checkpoint checkpoints/best_model.pt
"""

import os
import sys
import math
import time
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_recall_fscore_support, roc_auc_score,
    precision_recall_curve, classification_report,
)
from sklearn.manifold import TSNE

from model import SiamesePlagiarismDetector, SupConLoss, PairwiseContrastiveLoss
from data import buildDataloaders


# ---------------------------------------------------------------------------
# LR Schedule: Linear Warmup → Cosine Decay
# ---------------------------------------------------------------------------

def getWarmupCosineSchedule(
    optimizer: AdamW,
    numWarmupSteps: int,
    numTrainingSteps: int,
    minLrRatio: float = 0.1,
) -> LambdaLR:
    def lrLambda(currentStep: int) -> float:
        if currentStep < numWarmupSteps:
            return float(currentStep) / float(max(1, numWarmupSteps))
        progress = float(currentStep - numWarmupSteps) / float(
            max(1, numTrainingSteps - numWarmupSteps)
        )
        cosineDecay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return max(minLrRatio, cosineDecay)

    return LambdaLR(optimizer, lrLambda)


# ---------------------------------------------------------------------------
# Metric Utilities
# ---------------------------------------------------------------------------

@torch.no_grad()
def computeBatchMetrics(
    zA: torch.Tensor,
    zB: torch.Tensor,
    labels: torch.Tensor,
    threshold: float = 0.8,
) -> dict:
    cosSim = (zA * zB).sum(dim=-1)
    preds = (cosSim >= threshold).long()
    correct = (preds == labels).float().mean().item()
    return {
        "accuracy": correct,
        "mean_cos_sim_pos": cosSim[labels == 1].mean().item() if (labels == 1).any() else 0.0,
        "mean_cos_sim_neg": cosSim[labels == 0].mean().item() if (labels == 0).any() else 0.0,
    }


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def trainOneEpoch(
    model, loader, optimizer, scheduler, scaler,
    criterionSupcon, criterionPair, device, epoch,
    gradClip=1.0, logEvery=50, lambdaPair=0.5,
) -> dict:
    model.train()
    totalLoss = totalSupcon = totalPair = totalAcc = 0.0
    nSteps = 0
    t0 = time.time()

    for step, batch in enumerate(loader):
        idsA  = batch["inputIdsA"].to(device, non_blocking=True)
        mskA  = batch["attentionMaskA"].to(device, non_blocking=True)
        idsB  = batch["inputIdsB"].to(device, non_blocking=True)
        mskB  = batch["attentionMaskB"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type=device.type):
            zA, zB = model(idsA, mskA, idsB, mskB)
            zCat      = torch.cat([zA, zB], dim=0)
            labelsCat = torch.cat([labels, labels], dim=0)
            lossSupcon = criterionSupcon(zCat, labelsCat)
            lossPair   = criterionPair(zA, zB, labels)
            loss        = lossSupcon + lambdaPair * lossPair

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradClip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        totalLoss   += loss.item()
        totalSupcon += lossSupcon.item()
        totalPair   += lossPair.item()
        metrics = computeBatchMetrics(zA.detach(), zB.detach(), labels)
        totalAcc += metrics["accuracy"]
        nSteps += 1

        if (step + 1) % logEvery == 0:
            lr = scheduler.get_last_lr()[0]
            print(
                f"  Epoch {epoch:03d} | Step {step+1:04d}/{len(loader)} "
                f"| Loss {loss.item():.4f} (supcon={lossSupcon.item():.4f}, "
                f"pair={lossPair.item():.4f}) "
                f"| Acc {metrics['accuracy']:.3f} | LR {lr:.2e}"
            )

    elapsed = time.time() - t0
    return {
        "loss":        totalLoss  / nSteps,
        "lossSupcon": totalSupcon / nSteps,
        "lossPair":   totalPair  / nSteps,
        "accuracy":    totalAcc   / nSteps,
        "elapsed_s":   elapsed,
    }


@torch.no_grad()
def validate(model, loader, criterionSupcon, criterionPair, device, lambdaPair=0.5) -> dict:
    model.eval()
    totalLoss = totalAcc = 0.0
    nSteps = 0

    for batch in loader:
        idsA  = batch["inputIdsA"].to(device, non_blocking=True)
        mskA  = batch["attentionMaskA"].to(device, non_blocking=True)
        idsB  = batch["inputIdsB"].to(device, non_blocking=True)
        mskB  = batch["attentionMaskB"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with autocast(device_type=device.type):
            zA, zB = model(idsA, mskA, idsB, mskB)
            zCat      = torch.cat([zA, zB], dim=0)
            labelsCat = torch.cat([labels, labels], dim=0)
            loss = criterionSupcon(zCat, labelsCat) + lambdaPair * criterionPair(zA, zB, labels)

        totalLoss += loss.item()
        totalAcc  += computeBatchMetrics(zA, zB, labels)["accuracy"]
        nSteps    += 1

    return {"val_loss": totalLoss / nSteps, "val_accuracy": totalAcc / nSteps}


def cmdTrain(args):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[INFO] Using device: {device}")

    from datasets import load_dataset
    print("[INFO] Loading POJ-104 clone detection dataset...")
    ds = load_dataset("google/code_x_glue_cc_clone_detection_poj104")

    # Use the pre-defined splits (using only 20% to speed up training to ~1 hour)
    trainLimit = len(ds["train"]["code"]) // 5
    realTrain = ds["train"]["code"][:trainLimit]
    trainLabels = [int(lbl) for lbl in ds["train"]["label"]][:trainLimit]

    valLimit = len(ds["validation"]["code"]) // 5
    realVal = ds["validation"]["code"][:valLimit]
    valLabels = [int(lbl) for lbl in ds["validation"]["label"]][:valLimit]

    print(f"[INFO] Loaded {len(realTrain)} train and {len(realVal)} val submissions.")

    trainLoader, valLoader = buildDataloaders(
        trainSubmissions=realTrain,
        valSubmissions=realVal,
        trainLabels=trainLabels,
        valLabels=valLabels,
        tokenizerName=args.modelName,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_length=args.max_length,
    )

    model = SiamesePlagiarismDetector(
        modelName=args.modelName,
        projectionDim=128,
        freezeLayers=args.freezeLayers,
    ).to(device)
    print(f"[INFO] Trainable params: {model.numTrainableParams():,}")

    noDecay = {"bias", "LayerNorm.weight"}
    params = [
        {"params": [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in noDecay) and p.requires_grad],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters()
                    if any(nd in n for nd in noDecay) and p.requires_grad],
         "weight_decay": 0.0},
    ]
    optimizer  = AdamW(params, lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    totalSteps   = len(trainLoader) * args.epochs
    warmupSteps  = int(totalSteps * args.warmup_ratio)
    scheduler     = getWarmupCosineSchedule(optimizer, warmupSteps, totalSteps)
    criterionSupcon = SupConLoss(temperature=args.temperature)
    criterionPair   = PairwiseContrastiveLoss(margin=args.margin)
    scaler = GradScaler(device.type, enabled=(device.type == "cuda"))

    ckptDir = Path(args.output_dir)
    ckptDir.mkdir(parents=True, exist_ok=True)
    bestValLoss = float("inf")
    history = []

    print(f"[INFO] Training for {args.epochs} epochs | {totalSteps} total steps")
    print("-" * 70)

    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*70}\n EPOCH {epoch}/{args.epochs}\n{'='*70}")
        trainMetrics = trainOneEpoch(
            model, trainLoader, optimizer, scheduler, scaler,
            criterionSupcon, criterionPair, device, epoch,
            gradClip=args.gradClip, logEvery=args.logEvery, lambdaPair=args.lambdaPair,
        )
        valMetrics = validate(
            model, valLoader, criterionSupcon, criterionPair,
            device, lambdaPair=args.lambdaPair,
        )
        history.append({**trainMetrics, **valMetrics, "epoch": epoch})

        print(
            f"\n[Epoch {epoch:03d}] "
            f"Train Loss={trainMetrics['loss']:.4f} Acc={trainMetrics['accuracy']:.3f} | "
            f"Val Loss={valMetrics['val_loss']:.4f} Val Acc={valMetrics['val_accuracy']:.3f} | "
            f"Time={trainMetrics['elapsed_s']:.1f}s"
        )

        if valMetrics["val_loss"] < bestValLoss:
            bestValLoss = valMetrics["val_loss"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": bestValLoss,
                "args": vars(args),
            }, ckptDir / "best_model.pt")
            print(f"  ✓ Checkpoint saved → {ckptDir / 'best_model.pt'}")

        if epoch % args.save_every == 0:
            torch.save(model.state_dict(), ckptDir / f"epoch_{epoch:03d}.pt")

    print(f"\n[INFO] Training complete. Best val loss: {bestValLoss:.4f}")
    return model, history


# ---------------------------------------------------------------------------
# Evaluation Pipeline
# ---------------------------------------------------------------------------

@torch.no_grad()
def extractEmbeddings(model, loader, device):
    model.eval()
    all_za, all_zb, all_labels, all_sims = [], [], [], []
    for batch in loader:
        idsA  = batch["inputIdsA"].to(device)
        mskA  = batch["attentionMaskA"].to(device)
        idsB  = batch["inputIdsB"].to(device)
        mskB  = batch["attentionMaskB"].to(device)
        labels = batch["label"]
        zA, zB = model(idsA, mskA, idsB, mskB)
        all_za.append(zA.cpu())
        all_zb.append(zB.cpu())
        all_labels.append(labels)
        all_sims.append((zA * zB).sum(dim=-1).cpu())
    return (
        torch.cat(all_za).numpy(),
        torch.cat(all_zb).numpy(),
        torch.cat(all_labels).numpy(),
        torch.cat(all_sims).numpy(),
    )


def evaluateClassification(labels, cosSims, threshold=0.8, findBestThreshold=True) -> dict:
    if findBestThreshold:
        prec, rec, thr = precision_recall_curve(labels, cosSims)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        threshold = float(thr[np.argmax(f1[:-1])])
        print(f"[INFO] Optimal threshold: {threshold:.4f}")

    preds = (cosSims >= threshold).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(labels, cosSims)
    except ValueError:
        auc = float("nan")

    print("\n" + "=" * 50)
    print("  CLASSIFICATION EVALUATION REPORT")
    print("=" * 50)
    print(f"  Threshold : {threshold:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print("=" * 50)
    print(classification_report(labels, preds, target_names=["Original", "Plagiarism"]))

    return {"threshold": threshold, "precision": prec, "recall": rec, "f1_score": f1, "roc_auc": auc}


def plotSimilarityDistribution(labels, cosSims, threshold, savePath="sim_distribution.png"):
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")
    bins = np.linspace(-1, 1, 60)
    ax.hist(cosSims[labels == 1], bins=bins, alpha=0.7, color="#4C72B0", label="Plagiarism (label=1)", density=True)
    ax.hist(cosSims[labels == 0], bins=bins, alpha=0.7, color="#C44E52", label="Non-Plagiarism (label=0)", density=True)
    ax.axvline(threshold, color="#FFD700", linestyle="--", linewidth=2, label=f"Threshold = {threshold:.3f}")
    ax.set_xlabel("Cosine Similarity", color="white", fontsize=13)
    ax.set_ylabel("Density", color="white", fontsize=13)
    ax.set_title("Cosine Similarity Distribution", color="white", fontsize=15, fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values(): spine.set_edgecolor("#30363d")
    ax.legend(facecolor="#21262d", labelcolor="white", fontsize=11)
    fig.tight_layout()
    fig.savefig(savePath, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"[INFO] Saved → {savePath}")
    plt.close(fig)


def plotTsne(embeddings, labels, savePath="tsne_plot.png", perplexity=30.0, nIter=1000):
    tsne = TSNE(n_components=2, perplexity=perplexity, max_iter=nIter,
                random_state=42, metric="cosine", init="pca", learning_rate="auto")
    print("[INFO] Running t-SNE …")
    z2d = tsne.fit_transform(embeddings)

    fig, ax = plt.subplots(figsize=(12, 9))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")
    for lbl, color, name in [(1, "#4C72B0", "Clone / Plagiarism"), (0, "#C44E52", "Different Logic")]:
        mask = labels == lbl
        ax.scatter(z2d[mask, 0], z2d[mask, 1], c=color, alpha=0.75, s=35, linewidths=0, label=name)
    ax.set_title("t-SNE of 128-d Code Embeddings\nLogic Clones Cluster · Different Algorithms Diverge",
                 color="white", fontsize=16, fontweight="bold", pad=14)
    ax.set_xlabel("t-SNE Dim 1", color="#8b949e", fontsize=12)
    ax.set_ylabel("t-SNE Dim 2", color="#8b949e", fontsize=12)
    ax.tick_params(colors="#8b949e")
    for spine in ax.spines.values(): spine.set_edgecolor("#21262d")
    ax.legend(facecolor="#161b22", labelcolor="white", fontsize=11, markerscale=1.5,
              framealpha=0.8, edgecolor="#30363d")
    fig.tight_layout()
    fig.savefig(savePath, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"[INFO] Saved → {savePath}")
    plt.close(fig)


def cmdEvaluate(args):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[INFO] Device: {device}")

    model = SiamesePlagiarismDetector(modelName=args.modelName).to(device)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        print(f"[INFO] Loaded checkpoint: {args.checkpoint}")
    model.eval()

    from datasets import load_dataset
    print("[INFO] Loading POJ-104 clone detection dataset...")
    ds = load_dataset("google/code_x_glue_cc_clone_detection_poj104")

    # Evaluate on a subset of the test split for speed, or full if you have time
    # We take 500 samples to generate 1000 pairs (500 pos, 500 neg) for evaluation plots
    testSubmissions = ds["test"]["code"][:500]
    testLabels = [int(lbl) for lbl in ds["test"]["label"]][:500]

    _, testLoader = buildDataloaders(
        trainSubmissions=testSubmissions[:16], # Dummy
        valSubmissions=testSubmissions,
        trainLabels=testLabels[:16],
        valLabels=testLabels,
        tokenizerName=args.modelName,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_length=args.max_length,
    )

    zA, zB, labels, cosSims = extractEmbeddings(model, testLoader, device)
    print(f"[INFO] Extracted {len(labels)} pairs. Positive: {labels.sum()}/{len(labels)}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    results = evaluateClassification(labels, cosSims, args.threshold, args.findBestThreshold)
    plotSimilarityDistribution(labels, cosSims, results["threshold"], str(out / "sim_distribution.png"))

    all_emb = np.concatenate([zA, zB], axis=0)
    all_lbl = np.concatenate([labels, labels], axis=0)
    plotTsne(all_emb, all_lbl, str(out / "tsne_plot.png"), args.tsne_perplexity, args.tsne_iter)

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parseArgs():
    p = argparse.ArgumentParser(description="Semantic Plagiarism Detector")
    sub = p.add_subparsers(dest="command", required=True)

    # ── train ──
    t = sub.add_parser("train", help="Train the Siamese model")
    t.add_argument("--modelName",   default="microsoft/graphcodebert-base")
    t.add_argument("--epochs",       type=int,   default=20)
    t.add_argument("--batch_size",   type=int,   default=16)
    t.add_argument("--max_length",   type=int,   default=512)
    t.add_argument("--lr",           type=float, default=2e-5)
    t.add_argument("--weight_decay", type=float, default=0.01)
    t.add_argument("--warmup_ratio", type=float, default=0.1)
    t.add_argument("--temperature",  type=float, default=0.07)
    t.add_argument("--margin",       type=float, default=1.0)
    t.add_argument("--lambdaPair",  type=float, default=0.5)
    t.add_argument("--gradClip",    type=float, default=1.0)
    t.add_argument("--freezeLayers",type=int,   default=0)
    t.add_argument("--num_workers",  type=int,   default=4)
    t.add_argument("--logEvery",    type=int,   default=50)
    t.add_argument("--save_every",   type=int,   default=5)
    t.add_argument("--output_dir",   default="checkpoints/")

    # ── evaluate ──
    e = sub.add_parser("evaluate", help="Evaluate and visualise the model")
    e.add_argument("--modelName",          default="microsoft/graphcodebert-base")
    e.add_argument("--checkpoint",          default=None)
    e.add_argument("--batch_size",          type=int,   default=16)
    e.add_argument("--max_length",          type=int,   default=512)
    e.add_argument("--threshold",           type=float, default=0.8)
    e.add_argument("--findBestThreshold", action="store_true", default=True)
    e.add_argument("--tsne_perplexity",     type=float, default=30.0)
    e.add_argument("--tsne_iter",           type=int,   default=1000)
    e.add_argument("--output_dir",          default="evaluation_results/")

    return p.parseArgs()


if __name__ == "__main__":
    args = parseArgs()
    if args.command == "train":
        cmdTrain(args)
    elif args.command == "evaluate":
        cmdEvaluate(args)
