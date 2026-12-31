"""One-off patch: --model-remote REPO@REVISION in tools/convert/__main__.py."""
from pathlib import Path

p = Path("tools/convert/__main__.py")
s = p.read_text()

old_import = "from .sources.safetensors import SafetensorsSource\n"
new_import = ("from .sources.safetensors import SafetensorsSource\n"
              "from .sources.hf_remote import RemoteSafetensorsSource\n")
assert s.count(old_import) == 1, "import"
s = s.replace(old_import, new_import)

old_base = "        base = stack.enter_context(SafetensorsSource(args.model))\n"
new_base = ("        base = stack.enter_context(SafetensorsSource(args.model))\n"
            "        if args.model_remote is not None:\n"
            "            # --model stays the folder of the release's configuration and tokenizer\n"
            "            # resources; the weights are read from the hub by byte range, so a\n"
            "            # checkpoint larger than the free disk still converts.\n"
            "            repo, _, revision = args.model_remote.rpartition('@')\n"
            "            if not repo or not revision:\n"
            "                raise ValueError('--model-remote takes REPO@REVISION')\n"
            "            base.close()\n"
            "            base = stack.enter_context(\n"
            "                RemoteSafetensorsSource(repo, revision, args.model,\n"
            "                                        cache_bytes=args.model_remote_cache_mib << 20)\n"
            "            )\n")
assert s.count(old_base) == 1, "base"
s = s.replace(old_base, new_base)

anchor = '    parser.add_argument(\n        "--recipe",'
assert s.count(anchor) == 1, "anchor"
addition = (
    '    parser.add_argument(\n'
    '        "--model-remote",\n'
    '        default=None,\n'
    '        metavar="REPO@REVISION",\n'
    '        help="read the weights of --model from this Hugging Face revision by byte range "\n'
    '             "instead of from local safetensors files",\n'
    '    )\n'
    '    parser.add_argument(\n'
    '        "--model-remote-cache-mib",\n'
    '        type=int,\n'
    '        default=8192,\n'
    '        help="how much memory the remote source keeps fetched tensors in (default 8192)",\n'
    '    )\n'
)
s = s.replace(anchor, addition + anchor)

p.write_text(s)
print("patched tools/convert/__main__.py for --model-remote")
