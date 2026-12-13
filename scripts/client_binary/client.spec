from pathlib import Path

from PyInstaller.utils.hooks import copy_metadata


package_dir = Path(SPECPATH)
analysis = Analysis(
    [str(package_dir / "entry.py")],
    pathex=[str(package_dir.parent)],
    datas=sum(
        (copy_metadata(name, recursive=True) for name in ("torch", "transformers", "peft")),
        [],
    ) + [(str(package_dir.parent / "fedlora/distributed/client_ui"), "fedlora/distributed/client_ui")],
    hiddenimports=[
        # Transformers resolves model and tokenizer classes lazily.
        "transformers.models.bloom.modeling_bloom",
        "transformers.models.gpt_neo.modeling_gpt_neo",
        "transformers.models.gpt2.tokenization_gpt2",
        "transformers.models.gpt2.tokenization_gpt2_fast",
    ],
    excludes=["bitsandbytes"],
)
archive = PYZ(analysis.pure)
client = EXE(
    archive,
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    name="fedlora-client",
    console=True,
    upx=False,
)
