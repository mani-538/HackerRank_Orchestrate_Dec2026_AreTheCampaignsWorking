

\# Are the Campaigns Working?



An agentic marketing campaign analysis and budget allocation system built using Python and local AI.



This project analyzes marketing campaign data, evaluates performance metrics and constraints, and generates evidence-based budget allocation decisions.



It combines deterministic Python calculations with a locally running Ollama language model (`qwen2.5-coder:3b`).



\## Key Features



\- Evidence-based campaign analysis using SQLite.

\- Marketing request processing through CSV files.

\- Deterministic performance metric calculations.

\- Campaign budget and constraint validation.

\- Local AI integration using Ollama.

\- Automated decision validation and retry handling.

\- Creative asset metadata inspection.

\- Resumable execution and automated evaluation.



\## Technology Stack



\- Python

\- SQLite

\- Ollama

\- Qwen 2.5 Coder 3B

\- Pillow

\- FFmpeg / FFprobe

\- pytest



\## Project Structure



```text

code/

|-- agent/

|-- creative/

|-- data/

|-- evaluation/

|-- metrics/

|-- tests/

|-- main.py

|-- README.md

|-- requirements.txt

```



\## Prerequisites



\- Python 3.10+

\- Ollama

\- FFmpeg and FFprobe



Download the model:



```bash

ollama pull qwen2.5-coder:3b

```



\## Installation



Install dependencies:



```bash

pip install -r code/requirements.txt

```



\## Run the Project



```bash

python -m code.main --model qwen2.5-coder:3b --output output.csv

```



The original challenge dataset is not included. You must provide the required input data separately.



\## Run Tests



```bash

python -m pytest code/tests -v

```



\## Important Notes



\- Challenge datasets are excluded.

\- Generated submission files and development traces are excluded.

\- Ollama must be running locally.

\- Results depend on the supplied data and local model environment.



\## Author



Manikandan M



GitHub: https://github.com/mani-538



