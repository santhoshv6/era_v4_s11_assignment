# Kannada BPE Tokenizer - From Scratch Implementation

A from-scratch Byte-Pair Encoding (BPE) tokenizer for the Kannada language, built as part of an NLP course assignment.

## 🎯 Project Goals

Build a custom BPE tokenizer for Kannada that achieves:
- ✅ Vocabulary size > 5,000 tokens
- ✅ Compression ratio ≥ 3.0
- ✅ Fully from-scratch implementation (no pre-built tokenizer libraries)

## 📊 Final Results

| Metric | Target | Achieved | Status |
|--------|--------|----------|--------|
| Vocabulary Size | >5,000 | **6,000** | ✅ PASSED |
| Compression Ratio | ≥3.0 | **9.301** | ✅ PASSED |
| Training Time | - | 502.1 min (~8.4 hrs) | ✅ |
| Test Accuracy | - | 100% (4/4 tests) | ✅ |

## 🚀 Technical Implementation

### Algorithm: Byte-Pair Encoding (BPE)
- **From-scratch** Python implementation
- ByteLevel pre-tokenization with regex patterns
- Iterative merge operations (5,744 merges)
- Checkpoint-based training for long sessions

### Dataset
- **Source**: [CulturaX-Kn](https://huggingface.co/datasets/Kannada-LLM-Labs/CulturaX-Kn)
- **Size**: 500,000 samples (~1.5GB corpus)
- **Final training corpus**: 30MB subset
- **Language**: Kannada (Indian language)

### Key Features
1. **Regex Pre-tokenization**: Kannada Unicode range (U+0C80-U+0CFF) handling
2. **Checkpoint Resume**: Auto-resume training after interruptions
3. **Memory Efficient**: Streaming data loading to handle large datasets
4. **Byte-Level Encoding**: UTF-8 byte sequence merging

## 📁 Project Structure

kannada-bpe-tokenizer/
├── README.md
├── s11-assignment.ipynb # Main training notebook
├── logs.txt # Complete training logs
├── kannada_bpe_final.pkl # Trained tokenizer (6K vocab)
├── kannada_bpe_v6000.pkl # Alternative save format
├── vocab_info.json # Vocabulary metadata
├── checkpoints/ # Training checkpoints
│   ├── checkpoint_500.pkl
│   ├── checkpoint_1000.pkl
│   └── ...
└── screenshots/
    └── huggingface_demo.png # HF Spaces screenshot

## 🔧 Installation & Usage

### Requirements
```bash
pip install datasets tqdm
```

### Training the Tokenizer
```python
from kannada_bpe import CheckpointBPETokenizer

# Initialize
tokenizer = CheckpointBPETokenizer(vocab_size=6000)

# Train
tokenizer.train(text_corpus, checkpoint_every=500)

# Save
tokenizer.save("kannada_bpe.pkl")
```

### Using the Tokenizer
```python
import pickle

# Load
with open('kannada_bpe_final.pkl', 'rb') as f:
    data = pickle.load(f)
tokenizer = CheckpointBPETokenizer()
tokenizer.vocab = data['vocab']
tokenizer.merges = data['merges']

# Encode
text = "ನಮಸ್ಕಾರ, ಇದು ಕನ್ನಡ"
tokens = tokenizer.encode(text)
print(f"Tokens: {tokens}")

# Decode
decoded = tokenizer.decode(tokens)
print(f"Decoded: {decoded}")
```

## 🧪 Test Results

All 4 test cases passed with perfect reconstruction:

| Test | Input | Tokens | Match |
|------|-------|--------|-------|
| 1 | "ನಮಸ್ಕಾರ, ಇದು..." | 8 | ✅ PERFECT |
| 2 | "ಕರ್ನಾಟಕ..." | 6 | ✅ PERFECT |
| 3 | "Hello123 World..." | 17 | ✅ PERFECT |
| 4 | "ಕನ್ನಡ ಸಂಖ್ಯೆಗಳು..." | 10 | ✅ PERFECT |

## 📈 Training Journey

### Challenges Faced
1. **12-hour Kaggle timeout**: Lost training at 91% (5200/5744 merges)
2. **RAM limitations**: Corpus size limited to 30MB to avoid crashes
3. **Slow training**: ~6s/iteration → 8.4 hours total

### Solutions Implemented
1. **Checkpoint system**: Auto-resume every 500 merges
2. **Streaming data loading**: Memory-efficient corpus handling
3. **Sequential processing**: Avoided multiprocessing overhead

### Performance Timeline
Merge 0: 15.40s/it
Merge 500: 7.24s/it
Merge 1000: 7.04s/it
Merge 2000: 6.28s/it
Merge 3000: 6.37s/it
Merge 4000: 6.22s/it
Merge 5000: 5.24s/it (final)

## 🌐 HuggingFace Spaces Demo

**Live Demo**: [Your HF Space URL]

Try the tokenizer interactively:
- Input Kannada text
- See token breakdown
- Real-time compression ratio calculation

![HuggingFace Demo](screenshots/huggingface_demo.png)

## 📚 Technical Details

### Vocabulary Composition
- **Base tokens**: 256 (all UTF-8 bytes)
- **Learned merges**: 5,744
- **Total vocabulary**: 6,000 tokens
- **Sample learned tokens**: Common Kannada character combinations

### Compression Performance
- **Average compression**: 9.301x
- **Original bytes**: ~31.4M (100K sample)
- **Compressed tokens**: ~10.7K

### Code Highlights
Core BPE merge function
```python
def _merge(self, ids, pair, new_id):
    """Replace all occurrences of pair with new_id"""
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair and ids[i+1] == pair:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids
```

## 🎓 Learning Outcomes

1. Deep understanding of BPE algorithm internals
2. Handling large-scale NLP datasets efficiently
3. Checkpoint/resume strategies for long training runs
4. Kannada language text processing
5. Production-ready tokenizer implementation

## 📝 References

- Original BPE Paper: [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)
- Dataset: [CulturaX-Kn on HuggingFace](https://huggingface.co/datasets/Kannada-LLM-Labs/CulturaX-Kn)
- Course: ERA V4 NLP Assignment

## 👤 Author

**Your Name**
- GitHub: [@yourusername](https://github.com/yourusername)
- Course: ERA V4 - Session 11 Assignment

## 📄 License

MIT License - Feel free to use for educational purposes

---

⭐ If you found this helpful, please star the repository!
