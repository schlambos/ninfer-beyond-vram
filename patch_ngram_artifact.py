"""One-off patch: port exp/qwen4-g7-opt's existing-table-artifact support to the Agnes branch.

The G7 Qwen4 conversion names the rows of an already converted n-gram table artifact
(--source ngram=TABLE.ninfer) instead of reading them, which is what lets the Agnes
artifact reuse the 38.15 GiB BF16 sidecar without repacking it. The Agnes branch took
upstream's tools/convert/qwen4_exp_ngram.py and tools/convert/__main__.py, which lack it.
"""
from pathlib import Path

main = Path("tools/convert/__main__.py")
s = main.read_text()
old = '''def _open_named_source(name: str, path: Path, block_sources: frozenset[str]):
    if path.suffix == ".gguf":'''
new = '''def _open_named_source(name: str, path: Path, block_sources: frozenset[str]):
    if name == "ngram" and path.suffix == ".ninfer":
        # An existing table artifact, named by a model stored without its table.
        from tools.artifact.reader import Artifact

        return Artifact(path)
    if path.suffix == ".gguf":'''
assert s.count(old) == 1, "open_named_source"
main.write_text(s.replace(old, new))

ngram = Path("tools/convert/qwen4_exp_ngram.py")
t = ngram.read_text()

old_head = '''def configure_ngram(model, recipe, table) -> None:
    """Select HF FP8 rows, Strata's FP8 table or a GGUF's stored rows for either text recipe."""
    from .qwen4_exp_gguf import configure_ngram_gguf
    from .sources.gguf import GGUFFile

'''
new_head = '''def configure_ngram_artifact(model, table) -> None:
    """Name the rows of an existing n-gram table artifact (`--source ngram=TABLE.ninfer`) without
    reading them, for a model stored without its table. The model then reads the named artifact at
    run time, so a table already converted for another release of the same architecture is not
    downloaded or packed twice."""
    if "ngram/table" in model.parameters:
        raise ValueError("--source ngram=TABLE.ninfer names the table of a model stored without it "
                         "(--components text,...); store rows from a GGUF or HF table")
    stored = table.directory.components.get("ngram", {}).get("config")
    if not isinstance(stored, dict):
        raise ValueError(f"{table.path}: not an n-gram table artifact")
    descriptor = model.components["ngram"]["config"]
    for key, value in descriptor.items():
        if stored.get(key) != value:
            raise ValueError(f"{table.path}: the table's {key} differs from the model's")
    # As in qwen4_exp/ngram_component.cpp::stored_rows, require the actual table,
    # not a text artifact that merely references it.
    binding = table.directory.bindings.get("ngram/table", {})
    obj = table.by_id.get(binding.get("object"))
    if (obj is None or obj.format != stored.get("format")
            or tuple(obj.shape) != (descriptor["rows"], descriptor["row_width"])):
        raise ValueError(f"{table.path}: missing or incompatible ngram/table object")
    digest = stored.get("table_sha256")
    if stored.get("format") not in ("bf16", "gguf_iq4_nl", "gguf_q8_0", "gguf_q5_1", FORMAT) or not (
            isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)):
        raise ValueError(f"{table.path}: the table artifact names no row format and SHA-256")
    descriptor["format"] = stored["format"]
    descriptor["table_sha256"] = digest
    print(f"naming the {stored['format']} n-gram table of {table.path} (SHA-256 {digest})",
          flush=True)


def configure_ngram(model, recipe, table) -> None:
    """Select HF FP8 rows, Strata's FP8 table or a GGUF's stored rows for either text recipe, or
    name an existing table artifact's rows (configure_ngram_artifact)."""
    from tools.artifact.reader import Artifact

    from .qwen4_exp_gguf import configure_ngram_gguf
    from .sources.gguf import GGUFFile

    if isinstance(table, Artifact):
        configure_ngram_artifact(model, table)
        return
'''
assert t.count(old_head) == 1, "configure_ngram head"
t = t.replace(old_head, new_head)

old_raise = '''        raise ValueError("--source ngram must name an HF safetensors table or a "
                         "GGUF")'''
new_raise = '''        raise ValueError("--source ngram must name an HF safetensors table, a BF16, IQ4_NL, Q5_1 "
                         "or Q8_0 GGUF, or an n-gram table artifact (.ninfer)")'''
assert t.count(old_raise) == 1, "raise"
t = t.replace(old_raise, new_raise)

ngram.write_text(t)
print("ported configure_ngram_artifact and the .ninfer ngram source")
