"""Check the installed-source ABI without importing vLLM/torch/NPU."""
import argparse
import ast
import hashlib
import json
from pathlib import Path


def fields(tree, name):
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    return {n.target.id for n in cls.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}


def check(root):
    root = Path(root)
    base = root / "vllm_ascend/ops/fused_moe"
    requirements = {
        "dataclass/token_dispatcher.py": {
            "MoETokenDispatchInput": {"hidden_states", "topk_weights", "topk_ids", "routing", "quant"}},
        "dataclass/moe_quant.py": {"MoEQuantParams": {"quant_type", "mxfp"}, "MoEMxfpParams": {"act_quant_type", "use_bf16"}},
        "dataclass/router_input.py": {"MoeRouterInput": {"expert_map", "global_redundant_expert_num", "mc2_mask", "apply_router_weight_on_input"}},
    }
    for file, classes in requirements.items():
        tree = ast.parse((base/file).read_text())
        for cls, required in classes.items():
            missing = required-fields(tree, cls)
            if missing:
                raise ValueError(f"{file}:{cls} missing {sorted(missing)}")
    path = base/"token_dispatcher.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TokenDispatcherWithAll2AllV")
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    if [a.arg for a in methods["token_dispatch"].args.args] != ["self", "token_dispatch_input"]:
        raise ValueError("token_dispatch ABI differs from reviewed dataclass-based implementation")
    if [a.arg for a in methods["token_combine"].args.args][:3] != ["self", "hidden_states", "combine_metadata"]:
        raise ValueError("token_combine ABI differs")
    return dict(status="SOURCE_CONTRACT_PASS", source=str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                limitation="static source check only; not import/operator/NPU execution validation")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", help="vllm-ascend repository root")
    print(json.dumps(check(p.parse_args().root), indent=2))
