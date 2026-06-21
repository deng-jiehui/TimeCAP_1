# TimeCAP Flow

This file summarizes the actual TimeCAP pipeline in this repository.

Relevant code paths:

- `encoder/data_provider/data_factory.py`
- `encoder/data_provider/data_loader.py`
- `encoder/run.py`
- `encoder/exp.py`
- `dataset/weather/gpt_contextualize.ipynb`
- `dataset/weather/gpt_predict_time.ipynb`
- `dataset/weather/gpt_predict_text.ipynb`
- `dataset/weather/gpt_predict_in-context.ipynb`
- `dataset/finance/gpt_contextualize.ipynb`
- `dataset/finance/gpt_predict_in-context.ipynb`
- `dataset/healthcare/gpt_contextualize.ipynb`
- `dataset/healthcare/gpt_predict_in-context.ipynb`
- `README.md`

## Overview

```mermaid
flowchart TD
    A["Raw dataset<br/>weather / finance / healthcare"] --> B["Build event-aligned samples<br/>time-series window + label + index"]

    B --> C["LLM contextualization<br/>gpt_contextualize.ipynb"]
    C --> C1["GPT-4 reads the time-series window<br/>and writes a short summary"]
    C1 --> D["gpt_summary/*.txt"]

    B --> E["Encoder data loader<br/>encoder/data_provider/data_loader.py"]
    D --> E
    E --> F["Encoder training / evaluation<br/>encoder/run.py + encoder/exp.py"]
    F --> G["Sample embeddings<br/>encoder/embeddings/*.pkl"]

    B --> H["Time-only prediction baseline<br/>gpt_predict_time.ipynb"]
    H --> H1["GPT-4 predicts directly from the numeric window"]
    H1 --> H2["gpt_predict_time/*.txt"]

    D --> I["Text-only prediction branch<br/>gpt_predict_text.ipynb"]
    I --> I1["GPT-4 predicts from the generated summary only"]
    I1 --> I2["gpt_predict_text/*.txt<br/>TimeCP"]

    D --> J["In-context prediction branch<br/>gpt_predict_in-context.ipynb"]
    G --> J
    B --> J
    J --> J1["Retrieve top-k similar training summaries<br/>with encoder embeddings"]
    J1 --> J2["Prompt GPT-4 with<br/>k reference summaries + outcomes + current summary"]
    J2 --> J3["gpt_predict_in-context/*.txt<br/>TimeCAP"]
```

## TimeCAP Core Loop

```mermaid
flowchart LR
    A["Current event i"] --> B["Current summary<br/>from gpt_summary"]
    A --> C["Current embedding<br/>from encoder/embeddings"]

    D["Training summaries"] --> E["Training embeddings"]
    F["Training labels"] --> G["Reference outcomes"]

    C --> H["Cosine similarity search"]
    E --> H
    H --> I["Top-k nearest training examples"]

    D --> J["Reference summaries"]
    I --> J
    I --> G

    B --> K["Current query summary"]
    J --> L["Prompt assembly"]
    G --> L
    K --> L

    L --> M["GPT-4 chat.completions.create"]
    M --> N["Predicted event label"]
```

## Branch Meanings

| Branch | Notebook | Input to GPT-4 | Output folder | Meaning |
|---|---|---|---|---|
| Time-only | `gpt_predict_time.ipynb` | raw time-series window | `gpt_predict_time/` | baseline using numbers only |
| Text-only | `gpt_predict_text.ipynb` | generated summary | `gpt_predict_text/` | TimeCP |
| In-context | `gpt_predict_in-context.ipynb` | generated summary + retrieved examples | `gpt_predict_in-context/` | TimeCAP |

## Encoder Role

The encoder is not the final TimeCAP predictor by itself.

It does two things that matter for TimeCAP:

1. It learns on paired inputs:
   - time-series window
   - generated summary from `gpt_summary`

2. It exports per-sample embeddings in `encoder/embeddings/*.pkl`, which the released
   `gpt_predict_in-context.ipynb` notebooks use for nearest-neighbor retrieval.

Code trail:

- `encoder/data_provider/data_loader.py`: loads time windows, labels, and `gpt_summary`
- `encoder/run.py`: starts training/testing
- `encoder/exp.py`: writes `embeddings/{setting}.pkl`

## Weather-Specific Flow

```mermaid
flowchart TD
    A["dataset/weather/time_series_<city>.pkl<br/>dataset/weather/indices.pkl<br/>dataset/weather/rain_<city>.pkl"] --> B["Take 24-hour window for each index"]
    B --> C["dataset/weather/gpt_contextualize.ipynb"]
    C --> D["dataset/weather/gpt_summary/<city>_<i>.txt"]

    D --> E["dataset/weather/gpt_predict_text.ipynb<br/>TimeCP"]
    B --> F["dataset/weather/gpt_predict_time.ipynb"]
    D --> G["dataset/weather/gpt_predict_in-context.ipynb<br/>TimeCAP"]
    H["encoder/embeddings/weather_<city>.pkl"] --> G
```

## Plain-Text Sequence

If Mermaid still renders too small in your IDE, this is the same pipeline in plain text:

1. Start from a time-series dataset with event-aligned indices and labels.
2. For each event index, extract a fixed history window.
3. Use `gpt_contextualize.ipynb` to turn that numeric window into a short textual summary.
4. Save the summary to `gpt_summary/`.
5. Train the encoder on paired inputs: `(time-series window, summary text)`.
6. Save encoder embeddings to `encoder/embeddings/*.pkl`.
7. Run one of three GPT prediction branches:
8. `gpt_predict_time.ipynb`: predict from raw numbers.
9. `gpt_predict_text.ipynb`: predict from summary only. This is TimeCP.
10. `gpt_predict_in-context.ipynb`: retrieve top-k similar training summaries using encoder embeddings, then predict from `examples + current summary`. This is TimeCAP.

## Naming From README

The repository README uses the following names:

- `gpt_predict_text`: TimeCP
- `gpt_predict_in-context`: TimeCAP

That distinction is important:

- TimeCP = summary-only prediction
- TimeCAP = summary + retrieved in-context examples
