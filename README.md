# Benchmarking Multi-Task Optimizers for Humanitarian Classification and Named Entity Recognition of Taglish Typhoon Tweets

Undergraduate research proposal for the BS Computer Science program at Centro Escolar University Makati. The working draft is also available on [Google Docs](https://docs.google.com/document/d/11MqyjGyLZe4C8vfm_4x5HcOJNn82ZTmzXOdGWrBxeiQ/edit).

## Authors

- Isaiah Raphael Almuena
- Prinz Edward Ducyogen
- Carlo Miguel Geronimo
- Kyle Uri Gabriel Lu
- Yngwie Sebastian Patricio

## Building the Manuscript

Tools (`quarto`, `typst`, `pandoc`, `python`) are managed with [mise](https://mise.jdx.dev/).

```bash
mise install
quarto render
```

The rendered PDF is written to `_book/`. To compile only the Typst figures:

```bash
mise run build-figures
```
