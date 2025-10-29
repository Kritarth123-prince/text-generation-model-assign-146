# 📚 Text Generation with LSTM

An AI that learns to write like classic books using deep learning!

---

## 🎯 What Does This Do?

This program:
1. Downloads a classic book (like Pride and Prejudice)
2. Learns the writing style
3. Generates new text that sounds similar
4. Saves the trained model for later use

---

## 🚀 Quick Start

```bash
python main.py
```

That's it! No configuration needed.

---

## 📦 What You Need

```bash
pip install numpy tensorflow requests
```

---

## 🧠 How It Works

### 1️⃣ **Download Books**
- Gets free books from Project Gutenberg
- Cleans the text (removes headers, weird symbols)

### 2️⃣ **Prepare Data**
- Breaks book into 40-character pieces
- Converts letters to numbers (a=1, b=2, etc.)
- Creates training examples

### 3️⃣ **Build AI Brain**
- 3-layer LSTM network
- Learns patterns like:
  - "th" usually go together
  - "the" is a common word
  - How sentences are structured

### 4️⃣ **Train**
- Reads the book 50 times (epochs)
- Gets better each time
- Stops early if not improving

### 5️⃣ **Generate Text**
- Give it a starting phrase
- It predicts next letters one by one
- Creates brand new sentences!

---

## 🎨 Features

✅ **Memory Efficient** - Uses data generator (no RAM issues)  
✅ **GPU Support** - 10x faster on GPU  
✅ **Auto-Save** - Saves best model automatically  
✅ **Smart Training** - Stops when learning plateaus  
✅ **Multiple Books** - Can train on several books at once  
✅ **Temperature Control** - Adjust creativity level  

---

## ⚙️ Settings You Can Change

```python
SEQUENCE_LENGTH = 40    # Letters to look at (bigger = better context)
BATCH_SIZE = 256        # Examples per step (bigger = faster on GPU)
EPOCHS = 50             # Max training rounds
LSTM_UNITS = 256        # Brain size (bigger = smarter)
```

---

## 📖 Available Books

Change `book_ids=[1342]` in code to:

```python
1342   → Pride and Prejudice
84     → Frankenstein  
11     → Alice in Wonderland
1661   → Sherlock Holmes
2701   → Moby Dick
```

Or use multiple:
```python
book_ids=[1342, 84, 11]  # Combines 3 books!
```

---

## 🎲 Temperature Guide

Controls how creative the AI is:

| Temp | Style | Best For |
|------|-------|----------|
| 0.3  | Conservative, predictable | Formal writing |
| 0.7  | Balanced | Most cases (recommended) |
| 1.0  | Creative | Stories |
| 1.5  | Wild, experimental | Fun experiments |

---

## 📊 Understanding Results

### **Accuracy**
- Shows how often AI guesses right letter
- 60-70% = Great! Makes sense
- 80%+ = Maybe memorizing (not creative)

### **Perplexity**  
- Measures "surprise" level
- Lower = Better
- 10-20 = Excellent
- 30+ = Needs more training

### **Diversity**
- Checks vocabulary variety
- 0.3-0.5 = Normal range
- Too low = Repetitive
- Too high = Random nonsense

---

## 📁 Files Generated

After running:

```
model_TIMESTAMP.keras          → Trained AI
preprocessor_TIMESTAMP.pkl     → Character dictionary
best_model.keras                → Best version saved
training_log.csv                → Progress chart
```

---

## 💡 Example Output

**Input:** `"it is a truth universally"`

**Output (Temp 0.7):**  
`"it is a truth universally acknowledged that a single man in possession of good fortune must be in want of a wife and she was not to be the first time..."`

---

## 🔄 Reuse Saved Model

```python
# Load model
model.load_model('model_TIMESTAMP.keras')

# Load character maps
with open('preprocessor_TIMESTAMP.pkl', 'rb') as f:
    preprocessor = pickle.load(f)

# Generate
text = model.generate_text(
    "hello world",
    preprocessor.char_to_idx,
    preprocessor.idx_to_char,
    length=500,
    temperature=0.7
)
print(text)
```

---

## 🛠️ Troubleshooting

**Problem:** Out of memory  
**Fix:** Set `BATCH_SIZE = 128`

**Problem:** Too slow  
**Fix:** Set `LSTM_UNITS = 128` or `STEP = 3`

**Problem:** Gibberish output  
**Fix:** Train longer or lower temperature to 0.5

**Problem:** Copies book exactly  
**Fix:** Higher temperature (1.2) or train on multiple books

---

## 🎯 What Makes Good Output?

✅ **Accuracy:** 60-70%  
✅ **Perplexity:** 10-20  
✅ **Diversity:** 0.4+  

If you hit these, your model is excellent!

---

## ⚡ Pro Tips

1. **First run?** Use defaults
2. **Better quality?** Increase `LSTM_UNITS` to 512
3. **Faster training?** Set `STEP = 3`
4. **Longer stories?** Set `length=1000` in generate
5. **Mix styles?** Train on multiple books

---

## 🏗️ Architecture Details

```
Input (40 chars)
    ↓
LSTM Layer 1 (256 units) + BatchNorm + Dropout
    ↓
LSTM Layer 2 (256 units) + BatchNorm + Dropout
    ↓
LSTM Layer 3 (256 units) + BatchNorm + Dropout
    ↓
Dense Layer (128 units) + Dropout
    ↓
Output (Softmax - probability of each letter)
```

**Why 3 layers?**
- Layer 1: Character patterns ("th", "ing")
- Layer 2: Word patterns ("the", "and")  
- Layer 3: Sentence structure

---

## 📈 Training Process

```
Epoch 1/50  → accuracy: 45%  val_accuracy: 48%
Epoch 5/50  → accuracy: 58%  val_accuracy: 60%
Epoch 10/50 → accuracy: 65%  val_accuracy: 67%
...
Best model saved! (epoch 23)
Early stopping - no improvement for 8 epochs
```

---

## 🎓 Learn More

**LSTM** = Long Short-Term Memory  
- Remembers patterns over long sequences
- Better than regular neural nets for text

**One-Hot Encoding** = Converting letters to binary  
- 'a' = [1,0,0,0...]  
- 'b' = [0,1,0,0...]

**Softmax** = Converts numbers to probabilities  
- Output adds up to 100%
- Picks most likely next character

---

## 🚀 Future Ideas

- Add more books for variety
- Try different architectures (GRU, Transformer)
- Generate poetry or song lyrics
- Fine-tune on specific authors

---

## 📝 License

Free to use! Experiment and have fun! 🎉

---

**Simple. Powerful. Ready to Go!** ✨
