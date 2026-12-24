# BLT-Protein

An independent, noncommercial research fork of [Meta's Byte Latent Transformer (BLT)](https://github.com/facebookresearch/blt), exploring its use with protein sequences. The original BLT architecture, implementation, released models, and publications are the work of Meta's BLT authors and contributors, not of this fork.

Protein-specific adaptations in this repository are maintained by **Kostantinos (Kosta) Vlasakakis** ([Kostalab](https://github.com/Kostalab)), Old Dominion University.

## Protein development status

The `main` branch contains the inherited BLT implementation and project documentation. The public [protein-jsonl-milestone branch](https://github.com/Kostalab/blt-protein/tree/protein-jsonl-milestone) contains the initial protein data pipeline ([June 12, 2026 milestone commit](https://github.com/Kostalab/blt-protein/commit/449a463058c803a88d8cf4e4c9cc294ef6de93d8)):

- Protein FASTA to BLT-compatible JSONL conversion, including residue validation and FASTA header metadata.
- A change to the inherited `ArrowFileIterator` to handle direct local JSONL protein input.
- A verification script to inspect sequence byte tokenization and static/byte patch lengths, with fallback readers/patching.
- Three small toy FASTA/JSONL smoke-test examples and instructions.

After setting up the BLT Python environment (see upstream instructions below), the published milestone can be inspected with:

```bash
git clone --branch protein-jsonl-milestone https://github.com/Kostalab/blt-protein.git
cd blt-protein
python scripts/fasta_to_blt_jsonl.py data/protein_toy/toy_proteins.fasta data/protein_toy/toy_proteins.jsonl
python scripts/verify_blt_protein_data.py data/protein_toy/toy_proteins.jsonl --limit 3
```

See the [toy data guide](https://github.com/Kostalab/blt-protein/blob/protein-jsonl-milestone/data/protein_toy/README.md). This is an initial data-loading milestone, not a published trained protein model or validated protein-science result. The verification script may use fallback paths when full BLT dependencies are unavailable.

## Original BLT research

BLT processes raw bytes in dynamically sized patches based on the predictability of the input. The original method and results are documented in [Pagnoni et al., ACL 2025](https://doi.org/10.18653/v1/2025.acl-long.453) ([preprint](https://arxiv.org/abs/2412.09871)). The original architecture illustration below is from Meta's BLT repository.

![Original Meta BLT architecture diagram](blt-figure.jpg)

## Upstream BLT quick start and documentation

The following inherited setup and model instructions describe Meta's general-purpose BLT implementation and released models. They are not evidence of a protein-trained model or a tested Wahab-specific setup. See [the upstream repository](https://github.com/facebookresearch/blt) for current instructions.

There are three ways you can create your environment.

### Option 1: conda + pip

Run these commands in your terminal or a script:

```bash
git clone https://github.com/facebookresearch/blt
cd blt
conda create -n blt python=3.12
conda activate blt
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu121
pip install ninja
pip install -v -U git+https://github.com/facebookresearch/xformers.git@de742ec3d64bd83b1184cc043e541f15d270c148
pip install -r requirements.txt
```

### Option 2: Slurm Job to Build Env

```bash
git clone https://github.com/facebookresearch/blt
cd blt

bash setup/create_env.sh
# or if you have access to a SLURM cluster
sbatch setup/create_env.sh
```

Once that is done you can activate the environment

```bash
conda activate blt_<date>
```

### Options 3 (experimental, reproducible): uv

Run the following to install the env using [uv](https://docs.astral.sh/uv/).
The main benefit of this method is that the build is reproducible since there is a lock file.

```bash
uv pip install --group pre_build --no-build-isolation
uv pip install --group compile_xformers --no-build-isolation
uv sync
uv run python download_blt_weights.py
uv run python demo.py "A BLT has"
```

## Downloading HF Model Weights and Generating Text

The original Meta BLT team released weights on HF for the [BLT 1B Model](https://huggingface.co/facebook/blt-1b) and [BLT 7B Model](https://huggingface.co/facebook/blt-7b).
For current Transformers support, consult the upstream project and [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/en/index).
You can follow these upstream instructions to load model weights, initialize a model, and generate text.
The upstream project tested these instructions on H100 GPUs; support on other hardware may differ.

1. On the model weights HF page, create a HuggingFace account, request access to weights, and wait for approval.
2. On the huggingface cli, login: `huggingface-cli login`

There are two upstream options: (1) load weights in Meta's training script or (2) load weights via the Hugging Face Hub.

## Load Weights via HF Hub

In your terminal:

```bash
python -m bytelatent.hf load-transformers --entropy-repo facebook/blt-entropy --blt-repo facebook/blt-1b --prompt "My test prompt" hub
```

In your own code:

```python
from bytelatent.transformer import LMTransformer
from bytelatent.model.blt import ByteLatentTransformer
from bytelatent.hf import BltTokenizerAndPatcher

entropy_repo = "facebook/blt-entropy"
blt_repo = "facebook/blt-1b"
entropy_model = LMTransformer.from_pretrained(entropy_repo)
blt_model = ByteLatentTransformer.from_pretrained(blt_repo)
tok_and_patcher = BltTokenizerAndPatcher.from_pretrained(blt_repo)
tokenizer = tok_and_patcher.tokenizer_args.build()
patcher = tok_and_patcher.patcher_args.build()
```

## Load Weights for Running BLT Train Script

1. Download the model weights with: `python download_blt_weights.py`, which will load to `hf-weights`
2. Run the generate demo: `python demo.py "A BLT has"`.

The demo generates text, but is also a good starting point for loading BLT in your own code.

## Downloading Training Data

Note: The original project described these instructions as experimental because BLT diverged from the Lingua code.

Use the provided script to download and prepare data from huggingface (among `fineweb_edu`, `fineweb_edu_10bt`, or `dclm_baseline_1.0`).
This command will download the `fineweb_edu` and prepare it for training in the `./data` directory, specifying the amount of memory `terashuf` (the tool used to shuffle samples) will be allocated. By default, the number of chunks (`nchunks`) is 32. If you are running on fewer than 32 GPUs, it is recommended to set `nchunks` to 1 or to match `nchunks` with the number of GPUs (`nchunks` = NGPUs). See [here](https://github.com/facebookresearch/lingua/issues/55#issuecomment-2483643076) for more details.

```bash
python setup/download_prepare_hf_data.py fineweb_edu <MEMORY> --data_dir ./data --seed 42 --nchunks <NCHUNKS>
```

to download tokenizer (here llama3), use the following script:

```bash
python setup/download_tokenizer.py llama3 <SAVE_PATH> --api_key <HUGGINGFACE_TOKEN>
```

Now launch a debug job to check if everything works. **The provided configurations are templates, you need to adapt them for them to work (change `dump_dir`, `data.root_dir`, `data.tokenizer.path`, etc ...)**

```bash
# stool stands for SLURM tool !
python -m bytelatent.stool script=bytelatent.train config=bytelatent/configs/debug.yaml nodes=1 partition=<partition>
# if you want to launch locally you can use torchrun
torchrun --nproc-per-node 8 -m bytelatent.train config=bytelatent/configs/debug.yaml
# or you can also launch on 1 GPU
python -m bytelatent.train  config=bytelatent/configs/debug.yaml
```

When using `stool`, if a job crashes, it can be relaunched using sbatch:

```bash
sbatch path/to/dump_dir/submit.slurm
```

## Linting

To lint, run the following command

```
bash dev/lint.sh
```

## Citation

The original BLT implementation is partially based on Meta Lingua. Cite both upstream projects when using this code; separately acknowledge Vlasakakis's protein-specific adaptations where used.

Original peer-reviewed BLT publication: [Pagnoni et al. (2025), ACL](https://doi.org/10.18653/v1/2025.acl-long.453). The original preprint citation is below.

```
@article{meta_blt,
  author = {Artidoro Pagnoni, Ram Pasunuru, Pedro Rodriguez, John Nguyen, Benjamin Muller, Margaret Li, Chunting Zhou, Lili Yu, Jason Weston, Luke Zettlemoyer, Gargi Ghosh, Mike Lewis, Ari Holtzman, Srinivasan Iyer},
  title = {Byte Latent Transformer: Patches Scale Better Than Tokens},
  url = {https://arxiv.org/abs/2412.09871},
  year = {2024}
}
```

Lingua Code

```
@misc{meta_lingua,
  author = {Mathurin Videau, Badr Youbi Idrissi, Daniel Haziza, Luca Wehrstedt, Jade Copet, Olivier Teytaud, David Lopez-Paz},
  title = {{Meta Lingua}: A minimal {PyTorch LLM} training library},
  url = {https://github.com/facebookresearch/lingua},
  year = {2024}
}
```

## License

The BLT code is partially based on Meta Lingua.

Original BLT code and inherited materials are credited to Meta Platforms, Inc. and its contributors. This fork retains the upstream [CC BY-NC 4.0 license](LICENSE). The protein-specific changes are identified in the milestone commit linked above; the project is intended for noncommercial research. Model weights, datasets and dependencies may have their own terms. No endorsement by Meta or the original authors is implied.
