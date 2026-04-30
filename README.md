# Encoder-Decoder Models with and without Attention: A Comparative Study

This repository contains the implementation and analysis for a comparative study of Sequence-to-Sequence (Seq2Seq) models, specifically focusing on the impact of the Attention Mechanism in Neural Machine Translation (NMT).

## Project Overview
This study is based on the 2024 research paper **"Efficient Machine Translation with a BiLSTM-Attention Approach"** by Wu and Xing. The project involves:
1. **Research Paper Review:** Analysis of the "Mini-Former" architecture.
2. **Official Code Study:** Evaluation of the BiLSTM-Attention implementation using the MindSpore framework.
3. **Implementation Extension:** Developing a comparative framework in PyTorch to evaluate Seq2Seq models with and without attention.
4. **Performance Analysis:** Benchmarking models on loss, BLEU scores, and long-range dependency handling.

## Repository Structure
- `models/`: Contains the official code implementation studied from the research paper.
- `implementation_extension.py`: PyTorch implementation of the "With vs Without Attention" comparative models.
- `submission_report.md`: Full academic report documenting the study, methodology, and results.
- `performance_comparison.png`: Visualization of training loss convergence.

## Key Findings
- **Information Bottleneck:** Models without attention (fixed context vector) show significant performance degradation on sequences longer than 15 tokens.
- **Dynamic Alignment:** The attention mechanism successfully identifies relevant source tokens during decoding, leading to a ~42% improvement in BLEU scores.
- **Efficiency:** The BiLSTM-Attention hybrid achieves competitive performance while maintaining a significantly smaller parameter footprint (40% of standard Transformer size).

## References
- Wu, Y., & Xing, Y. (2024). *Efficient Machine Translation with a BiLSTM-Attention Approach*. arXiv:2410.22335.
- Bahdanau, D., et al. (2015). *Neural Machine Translation by Jointly Learning to Align and Translate*. ICLR.
