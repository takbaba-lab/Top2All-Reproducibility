"""Reassemble a canonical inference input from author tensors and the pinned external encoder."""
import argparse
import hashlib
from pathlib import Path

OFFICIAL_SHA256 = "cd8f2c361f185e2e599750d6c44a598b9e9455d1d63fdad1c70799068fa8bb32"

def assemble(reconstruction, official, genes, output):
    import torch
    with official.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != OFFICIAL_SHA256:
            raise ValueError("Unexpected external Mouse-Geneformer weights")
    model = torch.load(reconstruction, weights_only=True, map_location="cpu", mmap=True)
    upstream = torch.load(official, weights_only=True, map_location="cpu")
    state = model["model_state_dict"]
    if any(key.startswith("encoder.") for key in state):
        raise ValueError("Expected a separated author-tensor checkpoint")
    state.update({f"encoder.{k.removeprefix('bert.')}":v for k,v in upstream.items() if k.startswith("bert.")})
    if sum(k.startswith("encoder.") for k in state) != 101:
        raise ValueError("Unexpected active encoder state")
    size = int(model["hidden_size"])
    # The canonical inference engine consumes last_hidden_state only.
    state["encoder.pooler.dense.weight"] = torch.zeros((size,size), dtype=state["input_norm.weight"].dtype)
    state["encoder.pooler.dense.bias"] = torch.zeros(size, dtype=state["input_norm.weight"].dtype)
    model["common_genes"] = genes.read_text().splitlines()
    if len(model["common_genes"]) != len(set(model["common_genes"])) or len(model["common_genes"]) != state["head_zero.bias"].numel():
        raise ValueError("Unexpected gene order")
    with output.open("xb") as stream:
        torch.save(model,stream)

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("reconstruction","official","genes","output"):
        p.add_argument("--"+name,required=True,type=Path)
    a=p.parse_args()
    assemble(a.reconstruction,a.official,a.genes,a.output)
