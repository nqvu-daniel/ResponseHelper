# ResponseHelper

A Streamlit prototype for text sentiment analysis and help drafting email replies or revisions. The app presents the analysis in a chat interface and includes sentence-level results. It uses Hugging Face Transformers for sentiment analysis and Gemma for text generation.

- [`app.py`](app.py) contains the interface and text-generation workflow.
- [`functions/main_function.py`](functions/main_function.py) contains the sentiment analysis.
- [`evaluation/`](evaluation) contains the evaluation notebook and supporting files.
- [`requirements.txt`](requirements.txt) lists the Python dependencies.

## Setup status

The Streamlit entry point is `app.py`. Running the full workflow requires a compatible Python and PyTorch setup, access to the model weights, and Hugging Face authentication for gated downloads. The application was not run end to end for this README.

## Attribution

This project started from the structure of [MusicTrendAnalysis](https://github.com/nqvu-daniel/MusicTrendAnalysis). It uses third-party models and libraries from Hugging Face (for example `nlptown/bert-base-multilingual-uncased-sentiment`, `tabularisai/multilingual-sentiment-analysis` and `google/gemma-2-2b-it`), each under its own license and terms.
