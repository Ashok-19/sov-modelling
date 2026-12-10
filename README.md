# Share of voice: sub-themes within topics

Takes a social listening file where every post already has a topic, and inside
each topic groups the posts into sub-themes. Each theme gets a short name and
a description. Everything runs on your own machine; nothing is sent to a cloud
service.

## What you need

- **Python 3.10 or newer.**
- **A GPU for the models.** An NVIDIA card with CUDA on Windows or Linux (4 GB
  of VRAM is enough), or an Apple Silicon Mac. 16 GB of RAM is recommended.
- **llama.cpp's `llama-server`**, built for your GPU. The steps for each
  system are below.
- About 8 GB of free disk for the two models. The first run downloads them
  into the repo's `model/` folder; after that everything works offline.

## Install

Pick your system. Each section sets up the Python environment and
`llama-server`, once.

<details>
<summary><b>Linux</b> (NVIDIA GPU)</summary>

```bash
# Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# llama-server with CUDA (needs the CUDA toolkit, cmake and a C++ compiler)
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j
export PATH="$HOME/llama.cpp/build/bin:$PATH"   # add this line to ~/.bashrc to keep it
cd -
```

Check it worked: `llama-server --version` and `nvidia-smi` should both print
something.

</details>

<details>
<summary><b>Windows</b> (NVIDIA GPU)</summary>

In PowerShell, from the repo folder:

```powershell
# Python environment
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For `llama-server`, download a ready-made build from the
[llama.cpp releases page](https://github.com/ggml-org/llama.cpp/releases):
take the `llama-…-bin-win-cuda-…-x64.zip` file and the matching
`cudart-llama-bin-win-cuda-…-x64.zip`, and unzip both into the same folder,
say `C:\llama`. Then tell the pipeline where it is:

```powershell
$env:LLAMA_SERVER = "C:\llama\llama-server.exe"
# to keep it for new windows too:
setx LLAMA_SERVER "C:\llama\llama-server.exe"
```

If PowerShell refuses to run `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. If `pip` fails
while building `hdbscan`, install the "Desktop development with C++" workload
from the Visual Studio Build Tools and try again.

</details>

<details>
<summary><b>macOS</b> (Apple Silicon)</summary>

```bash
# Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# llama-server (Homebrew's build uses the Mac's GPU through Metal)
brew install llama.cpp
```

Macs share memory between the CPU and GPU, so the CPU/GPU split that the
pipeline uses for 4 GB NVIDIA cards isn't needed. Turn it off:

```bash
export SOV_LLM_CPU_FFN_LAYERS=0   # add to ~/.zshrc to keep it
```

There's no `nvidia-smi` on a Mac, so the live display shows "GPU: not
available"; that's expected. Intel Macs aren't supported: they're too slow
for these models.

</details>

## Running

Activate the environment first (`source .venv/bin/activate`, or
`.venv\Scripts\Activate.ps1` on Windows), put your input file in `data/`, then:

```bash
python run.py --help                     # every option, with examples
python run.py --list-topics              # topics found in the input file
python run.py -t 9                       # just topic 9
python run.py -t 5 9 11                  # a few topics
python run.py                            # every topic
python run.py -i my_posts.csv -o results -t 9   # your own file and output folder
```

## Laptop mode (no NVIDIA GPU)

Without an NVIDIA GPU everything runs on the CPU, and the full-size models are
very slow there (hours for embedding, much longer for naming). `--light`
switches to smaller models from the same two families:

| Step | Default | `--light` |
| --- | --- | --- |
| Embedding | Qwen3-Embedding-4B (Q5_K_M) | Qwen3-Embedding-0.6B (Q8_0, ~0.6 GB) |
| Naming and merging | Gemma 4 E4B (Q4_K_M) | Gemma 4 E2B (Q4_K_M, ~3.1 GB) |
| Gemma thinking | on | off |
| Embedding request timeout | 10 min | 60 min |

```bash
python run.py -i prompt_results/sov_input_v1.json --light -t 6   # try the smallest topic first
python run.py -i prompt_results/sov_input_v1.json --light
```

The clustering method (PCA, UMAP, HDBSCAN, stability checks, splitting,
merging, leftover placement) is the same. Expect slightly less sharp clusters
and plainer theme names. Embeddings and LLM answers are cached per model, so
light and full runs never mix, and an interrupted run picks up where it stopped.
You still need `llama-server`; the CPU build is enough.

## Input file

An Excel file (`.xlsx`) or a CSV. Three columns are used; their names are
matched ignoring case, spaces and underscores, so `Post ID` and `Post_ID` both
work:

| Column | What it holds |
| --- | --- |
| `Post_ID` | an id for each post |
| `Cleaned Post Content`, or `Message` if there isn't one | the post text, used exactly as it is |
| `topics` | the topic, numbered like `9. Diagnosis & Healthcare Navigation` |

If the post text is in some other column, name it with `--text-column`. The
log says which columns it picked.

All other columns are carried through to the output untouched. For Excel, the
sheet is `Master Data` unless you pass `--sheet`. Topics called "Non-MS /
Noise" are skipped. If a topic is spelled several ways in the file (for
example `8. Mechanism_of_Action_R&D_Approvals`), all spellings with the same
number get the most common one, and the log lists them. Exact word-for-word
repeated posts are counted in the log and the live display; all of them are
kept and clustered.

### Using the Gemini prompt results

The MS classification prompt writes `results_v1.json`. Put it in
`prompt_results/` and convert it to this pipeline's input:

```bash
python prompt_results/make_sov_input.py prompt_results/results_v1.json
python run.py -i prompt_results/sov_input_v1.json
```

The converter keeps only `Post_ID`, `Message` and `topics`, numbers the 11
prompt topics 1-11 in the prompt's order, and drops posts marked "Not
MS-related" and posts the model never answered. See `prompt_results/README.md`.

## Output

In the output folder (`output/` unless you pass `-o`):

- `<name>.xlsx`
  - **Posts:** the rows of the topics you ran plus Topic, Cluster,
    Consolidated Theme, Theme Description, how the theme was assigned, and how
    close the post is to its theme. Rows from the Non-MS / Noise topic (and
    any without a topic) are included too, untouched, with blank theme
    columns and "skipped" in Theme Assigned By.
  - **Theme Summary:** one row per theme with its post count, description
    and the five most typical posts.
  - **Run Log:** the clustering settings and scores per topic, how long each
    stage took, and the total time for the run (`total`, in seconds).
- `<name>_runlog.json`: the same, with every setting that was tried.

`<name>` is `sov_themes_<date>_<time>` unless you pass `--output-name`. A full log of
every run is kept in `cache/run.log`.

## What you see while it runs

A live display with:

- the topics and where each one is (clustering, naming, merging, done),
  with its cluster count, theme count and noise share;
- a progress bar with a time estimate for the current step;
- the embedder's speed while it runs: tokens and posts per second for the last
  batch and on average, and how many posts came from the cache;
- the LLM's speed: generation tokens per second for the last call and on
  average, prompt reading speed, tokens per call, the context size and how
  many layers sit on the CPU, how many answers came from the cache, and a live
  timer while it's waiting on an answer;
- GPU memory, GPU load and RAM, so you can see if the machine is struggling;
- the latest events: settings chosen, each theme as it's named, merge
  decisions, and any warnings in yellow or errors in red.

When the run ends, the header and the log say how long it took in total.

If the output isn't a terminal (piped, or redirected to a file), you get plain
log lines instead.

## How it works

1. **Load** the file and tidy the topic names.
2. **Embed** every post with Qwen3-Embedding-4B (in llama.cpp, fully on the
   GPU). Vectors are cached in `cache/`, so a rerun only embeds new posts.
3. **Cluster each topic.** UMAP, then HDBSCAN. No number of clusters is ever
   set. A sweep of HDBSCAN settings is scored on DBCV and on how stable the
   result is across random seeds. Each cluster is then split again in the
   same way, until a split stops being stable.
4. **Keywords** per cluster (c-TF-IDF), used as hints for the next step.
5. **Name** each cluster with Gemma 4 E4B. It reads the whole cluster in one
   call (no chunking), and only that cluster's posts. Gemma thinks before it
   answers (up to 8k tokens). The context window is sized per topic to the
   biggest prompt plus the thinking budget, from 32k (all on the GPU, fastest)
   up to 128k, and grows mid-run if a prompt needs more. If a cluster is ever too big
   to fit, the log says so and the theme is flagged in the output.
6. **Merge** themes that are really the same. Each theme is compared with
   its nearest neighbours, using example posts from both, and merged only
   when they make the same point. There's no target count.
7. **Leftover posts** that HDBSCAN called noise go to the nearest theme if
   they're close enough, otherwise to "Other".

The embedding model and the LLM never run at the same time.

## Options worth knowing

| Option | What it does |
| --- | --- |
| `-t 5 9 11` | only these topic numbers (default: all) |
| `-i file.xlsx` / `-i file.csv` | input file |
| `--sheet "Master Data"` | Excel sheet to read |
| `--text-column Message` | the column with the post text, if it isn't found on its own |
| `-o folder` | output folder |
| `--output-name topic11` | base name of the result files (`topic11.xlsx`, `topic11_runlog.json`); reusing a name overwrites |
| `--leiden` | also run Leiden clustering as a cross-check |

Environment variables for unusual setups: `SOV_MODELS_DIR` (where models are
kept), `LLAMA_SERVER` (path to llama-server), `SOV_PORT` (port it uses), and
`SOV_LLM_CPU_FFN_LAYERS` (force how many Gemma layers keep their feed-forward
weights in RAM; by default it depends on the context size, see `src/config.py`,
and 0 suits a GPU bigger than 4 GB). The LLM settings can be changed the same
way: `SOV_LLM_THINKING_BUDGET` (default 8192 tokens), `SOV_LLM_THINKING=0` to
switch thinking off, and `SOV_LLM_CTX` (the largest context allowed, default
131072).

