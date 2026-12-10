# prompt_results

Put the Gemini classification output here (`results_v1.json` or `results_v2.json`
from the MS prompt test), then convert it and run the pipeline:

```
python prompt_results/make_sov_input.py prompt_results/results_v1.json
python run.py -i prompt_results/sov_input_v1.json --list-topics
python run.py -i prompt_results/sov_input_v1.json
```

`make_sov_input.py` keeps only what the pipeline reads (`Post_ID`, `Message`,
`topics`), numbers the topics in the prompt's order (1-11), and leaves out posts
marked "Not MS-related" and posts the model never answered.

Everything in this folder except this README and the script is ignored by git:
the JSON files hold client posts.
