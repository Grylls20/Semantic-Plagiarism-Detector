"""
data.py — Data Preprocessing, AST Extraction & Dataset
========================================================
Combines all data pipeline logic into one file:
  • C++ AST parsing via tree-sitter
  • Code obfuscation for synthetic positive pairs
  • PlagiarismPairDataset + DataLoader builder
"""

import re
import random
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
from collections import defaultdict

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

try:
    import tree_sitter_cpp as tscpp
    from tree_sitter import Language, Parser, Node
    CPP_LANGUAGE = Language(tscpp.language())
    parserAvailable = True
except ImportError:
    print("[WARN] tree-sitter-cpp not installed – falling back to token-only mode.")
    parserAvailable = False


# ---------------------------------------------------------------------------
# AST structures
# ---------------------------------------------------------------------------

STRUCTURAL_NODE_TYPES = {
    "function_definition", "if_statement", "for_statement",
    "while_statement", "do_statement", "switch_statement",
    "call_expression", "return_statement", "declaration",
    "assignment_expression", "binary_expression",
    "template_declaration", "class_specifier",
}

DECLARATION_TYPES = {"declaration", "parameter_declaration", "init_declarator"}


@dataclass
class ASTNode:
    nodeType: str
    text: str
    start_byte: int
    end_byte: int
    children: List["ASTNode"] = field(default_factory=list)


@dataclass
class ParsedSubmission:
    rawCode: str
    structuralTokens: List[str]
    dataFlowEdges: List[Tuple[int, int]]
    normalizedCode: str
    astDepth: int


def buildAst(node) -> ASTNode:
    return ASTNode(
        nodeType=node.type,
        text=node.text.decode("utf-8") if node.text else "",
        start_byte=node.start_byte,
        end_byte=node.end_byte,
        children=[buildAst(c) for c in node.children],
    )


def extractStructuralTokens(node: ASTNode, tokens: List[str], depth: int = 0) -> int:
    if node.nodeType in STRUCTURAL_NODE_TYPES:
        tokens.append(node.nodeType)
    maxD = depth
    for child in node.children:
        maxD = max(maxD, extractStructuralTokens(child, tokens, depth + 1))
    return maxD


def collectDefUse(node: ASTNode, varMap: Dict[str, int],
                     tokList: List[str], edges: List[Tuple[int, int]]):
    """Lightweight def-use analysis for data-flow edges."""
    if node.nodeType in DECLARATION_TYPES:
        for child in node.children:
            if child.nodeType == "identifier" and child.text:
                idx = len(tokList)
                tokList.append(f"DEF:{child.text}")
                varMap[child.text] = idx
        return
    if node.nodeType == "identifier" and node.text and node.text in varMap:
        useIdx = len(tokList)
        tokList.append(f"USE:{node.text}")
        edges.append((varMap[node.text], useIdx))
        return
    for child in node.children:
        collectDefUse(child, varMap, tokList, edges)


def normalizeCode(code: str, tree) -> str:
    """Replace identifiers with VAR_i, numeric literals with NUM_LIT."""
    counter = {"v": 0}
    mapping: Dict[str, str] = {}

    def walk(node):
        if node.type == "identifier":
            name = node.text.decode("utf-8")
            if name not in mapping:
                mapping[name] = f"VAR_{counter['v']}"
                counter["v"] += 1
        for c in node.children:
            walk(c)

    walk(tree.root_node)
    result = code
    for orig, canon in sorted(mapping.items(), key=lambda x: -len(x[0])):
        result = re.sub(rf"\b{re.escape(orig)}\b", canon, result)
    result = re.sub(r'"[^"]*"', "STR_LIT", result)
    result = re.sub(r"\b\d+(\.\d+)?\b", "NUM_LIT", result)
    return result


def parseCppSubmission(code: str) -> ParsedSubmission:
    """Full pipeline: parse → structural tokens → data-flow edges → normalize."""
    if not parserAvailable:
        tokens = code.split()
        return ParsedSubmission(code, tokens[:256], [], code, 0)

    parser = Parser(CPP_LANGUAGE)
    tree = parser.parse(code.encode("utf-8"))
    root = buildAst(tree.root_node)

    structuralTokens: List[str] = []
    depth = extractStructuralTokens(root, structuralTokens)

    dfTokens: List[str] = []
    dfEdges: List[Tuple[int, int]] = []
    collectDefUse(root, {}, dfTokens, dfEdges)

    normalized = normalizeCode(code, tree)
    return ParsedSubmission(code, structuralTokens, dfEdges, normalized, depth)


# ---------------------------------------------------------------------------
# Code Obfuscation for synthetic positive pairs
# ---------------------------------------------------------------------------

CPP_KEYWORDS = {
    "auto","break","case","catch","char","class","const","continue","default",
    "delete","do","double","else","enum","explicit","extern","false","float",
    "for","friend","goto","if","inline","int","long","mutable","namespace",
    "new","nullptr","operator","private","protected","public","register","return",
    "short","signed","sizeof","static","struct","switch","template","this","throw",
    "true","try","typedef","typeid","typename","union","unsigned","using","virtual",
    "void","volatile","while","std","cout","cin","endl","string","vector","map",
    "set","pair","int64_t","uint64_t","size_t","printf","scanf","include","define",
    "ifdef","ifndef","endif","pragma","once","main","ios","sync_with_stdio","tie",
}

prefixPool = [
    "alpha","beta","gamma","delta","eps","zeta","eta","theta","iota","kappa",
    "lam","mu","nu","xi","pi","rho","sigma","tau","upsilon","phi","chi","psi","omega",
]


def obfuscateVariableNames(code: str) -> str:
    identifiers = re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", code)
    uniqueIds = [x for x in dict.fromkeys(identifiers) if x not in CPP_KEYWORDS]
    pool = prefixPool[:]
    random.shuffle(pool)
    renameMap = {ident: f"{pool[i % len(pool)]}_{i}" for i, ident in enumerate(uniqueIds)}
    result = code
    for orig, new in sorted(renameMap.items(), key=lambda x: -len(x[0])):
        result = re.sub(rf"\b{re.escape(orig)}\b", new, result)
    return result


def swapForWhile(code: str) -> str:
    """Convert `for(init;cond;incr){` to `init; while(cond){ incr;`"""
    pattern = re.compile(r"for\s*\(\s*([^;]*);([^;]*);([^)]*)\)\s*\{", re.MULTILINE)
    def replacer(m):
        init, cond, incr = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        return f"{init};\nwhile ({cond}) {{\n    {incr};"
    return pattern.sub(replacer, code)


def insertDeadCode(code: str) -> str:
    snippets = [
        "\n    int _dead_var = 0; (void)_dead_var;\n",
        "\n    if (false) { /* dead branch */ }\n",
        "\n    /* nop */\n",
    ]
    return code + random.choice(snippets)


def generateObfuscatedVersion(code: str) -> str:
    """Apply a random subset of obfuscations to create a positive pair."""
    transforms = [obfuscateVariableNames, swapForWhile, insertDeadCode]
    random.shuffle(transforms)
    n = random.randint(1, len(transforms))
    result = code
    for fn in transforms[:n]:
        result = fn(result)
    return result


# ---------------------------------------------------------------------------
# Dataset & DataLoader
# ---------------------------------------------------------------------------

@dataclass
class SubmissionPair:
    codeA: str
    codeB: str
    label: int   # 1 = clone, 0 = different logic


class PlagiarismPairDataset(Dataset):
    """
    Positive pairs  (label=1): original + synthetically obfuscated copy.
    Negative pairs  (label=0): two submissions from different-logic groups.
    """

    def __init__(
        self,
        submissions: List[str],
        problemLabels: Optional[List[int]] = None,
        tokenizerName: str = "microsoft/graphcodebert-base",
        max_length: int = 512,
        negRatio: float = 1.0,
        seed: int = 42,
    ):
        random.seed(seed)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizerName)

        pairs: List[SubmissionPair] = []

        # Positive pairs
        for code in submissions:
            obf = generateObfuscatedVersion(code)
            pairs.append(SubmissionPair(codeA=code, codeB=obf, label=1))

        # Negative pairs
        nNeg = int(len(pairs) * negRatio)
        indices = list(range(len(submissions)))

        if problemLabels is not None:
            groups: Dict[int, List[int]] = defaultdict(list)
            for idx, pid in enumerate(problemLabels):
                groups[pid].append(idx)
            for _ in range(nNeg):
                pid = random.choice(list(groups.keys()))
                if len(groups[pid]) < 2:
                    continue
                i, j = random.sample(groups[pid], 2)
                pairs.append(SubmissionPair(submissions[i], submissions[j], 0))
        else:
            for _ in range(nNeg):
                i, j = random.sample(indices, 2)
                if i != j:
                    pairs.append(SubmissionPair(submissions[i], submissions[j], 0))

        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def encode(self, code: str) -> Dict:
        return self.tokenizer(
            code, max_length=self.max_length, padding="max_length",
            truncation=True, return_tensors="pt",
        )

    def __getitem__(self, idx: int):
        pair = self.pairs[idx]
        encA = self.encode(pair.codeA)
        encB = self.encode(pair.codeB)
        return {
            "inputIdsA":      encA["input_ids"].squeeze(0),
            "attentionMaskA": encA["attention_mask"].squeeze(0),
            "inputIdsB":      encB["input_ids"].squeeze(0),
            "attentionMaskB": encB["attention_mask"].squeeze(0),
            "label":            torch.tensor(pair.label, dtype=torch.long),
        }


def buildDataloaders(
    trainSubmissions: List[str],
    valSubmissions: List[str],
    trainLabels: Optional[List[int]] = None,
    valLabels:   Optional[List[int]] = None,
    tokenizerName: str = "microsoft/graphcodebert-base",
    batch_size: int = 16,
    num_workers: int = 4,
    max_length: int = 512,
) -> Tuple[DataLoader, DataLoader]:
    trainDs = PlagiarismPairDataset(trainSubmissions, trainLabels,
                                     tokenizerName, max_length)
    valDs   = PlagiarismPairDataset(valSubmissions, valLabels,
                                     tokenizerName, max_length)
    trainLoader = DataLoader(trainDs, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    valLoader   = DataLoader(valDs, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    return trainLoader, valLoader
