import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import requests
import re
import pickle
import os
from datetime import datetime

# ============================================================================
# PART 1: ENHANCED DATA PREPROCESSING
# ============================================================================

class TextDataPreprocessor:
    def __init__(self, sequence_length=40):
        self.sequence_length = sequence_length
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.vocab_size = 0
        
    def download_multiple_books(self, book_ids=[1342, 84, 11]):
        all_text = ""
        for book_id in book_ids:
            text = self.download_gutenberg_text(book_id)
            if text:
                all_text += "\n\n" + text
        return all_text
    
    def download_gutenberg_text(self, book_id=1342):
        url = f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt"
        print(f"Downloading Book ID {book_id}...")
        
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            text = response.text
            
            start = text.find("*** START OF THE PROJECT GUTENBERG")
            end = text.find("*** END OF THE PROJECT GUTENBERG")
            
            if start != -1:
                text = text[start:]
                text = text[text.find('\n')+1:]
            if end != -1:
                text = text[:end]
                
            print(f"  Downloaded {len(text)} characters")
            return text
        except Exception as e:
            print(f"  Error: {e}")
            return ""
    
    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r'[^a-z\s\.\,\!\?\'\"\-\;\:]', '', text)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n+', '\n', text)
        return text.strip()
    
    def build_vocabulary(self, text):
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: ch for i, ch in enumerate(chars)}
        print(f"\nVocabulary size: {self.vocab_size} characters")
        print(f"Characters: {''.join(chars)}")
        return self.vocab_size
    
    def create_sequence_indices(self, text, step=1):
        sequences_idx = []
        next_chars_idx = []
        
        for i in range(0, len(text) - self.sequence_length, step):
            seq = text[i:i + self.sequence_length]
            next_char = text[i + self.sequence_length]
            
            seq_idx = [self.char_to_idx[c] for c in seq]
            next_idx = self.char_to_idx[next_char]
            
            sequences_idx.append(seq_idx)
            next_chars_idx.append(next_idx)
        
        print(f"Created {len(sequences_idx):,} training sequences")
        return np.array(sequences_idx), np.array(next_chars_idx)
    
    def preprocess(self, book_ids=[1342], step=2):
        if len(book_ids) > 1:
            text = self.download_multiple_books(book_ids)
        else:
            text = self.download_gutenberg_text(book_ids[0])
        
        text = self.clean_text(text)
        print(f"\nTotal text length: {len(text):,} characters")
        
        self.build_vocabulary(text)
        X_indices, y_indices = self.create_sequence_indices(text, step)
        return X_indices, y_indices, text

# ============================================================================
# PART 2: OPTIMIZED DATA GENERATOR
# ============================================================================

class OneHotDataGenerator(keras.utils.Sequence):
    def __init__(self, X_indices, y_indices, vocab_size, sequence_length, 
                 batch_size=256, shuffle=True):
        self.X_indices = X_indices
        self.y_indices = y_indices
        self.vocab_size = vocab_size
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = np.arange(len(self.X_indices))
        self.on_epoch_end()
    
    def __len__(self):
        return int(np.ceil(len(self.X_indices) / self.batch_size))
    
    def __getitem__(self, index):
        start_idx = index * self.batch_size
        end_idx = min((index + 1) * self.batch_size, len(self.X_indices))
        batch_indices = self.indices[start_idx:end_idx]
        
        X_batch_indices = self.X_indices[batch_indices]
        y_batch_indices = self.y_indices[batch_indices]
        
        X_batch = np.zeros((len(batch_indices), self.sequence_length, 
                           self.vocab_size), dtype=np.float32)
        y_batch = np.zeros((len(batch_indices), self.vocab_size), dtype=np.float32)
        
        for i, (seq_idx, next_idx) in enumerate(zip(X_batch_indices, y_batch_indices)):
            for t, char_idx in enumerate(seq_idx):
                X_batch[i, t, char_idx] = 1
            y_batch[i, next_idx] = 1
        
        return X_batch, y_batch
    
    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

# ============================================================================
# PART 3: MODEL ARCHITECTURE
# ============================================================================

class TextGenerationModel:
    def __init__(self, vocab_size, sequence_length=40):
        self.vocab_size = vocab_size
        self.sequence_length = sequence_length
        self.model = None
        
    def build_model(self, lstm_units=256, num_layers=3, dropout_rate=0.3):
        model = keras.Sequential([
            layers.Input(shape=(self.sequence_length, self.vocab_size)),
            
            # First LSTM layer
            layers.LSTM(lstm_units, return_sequences=True),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            
            # Second LSTM layer
            layers.LSTM(lstm_units, return_sequences=True),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            
            # Third LSTM layer
            layers.LSTM(lstm_units),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            
            # Output layer
            layers.Dense(lstm_units // 2, activation='relu'),
            layers.Dropout(dropout_rate * 0.5),
            layers.Dense(self.vocab_size, activation='softmax')
        ])
        
        # Use optimizer with gradient clipping
        optimizer = keras.optimizers.Adam(
            learning_rate=0.001,
            clipnorm=1.0
        )
        
        model.compile(
            loss='categorical_crossentropy',
            optimizer=optimizer,
            metrics=['accuracy']
        )
        
        self.model = model
        print("\nModel Architecture:")
        model.summary()
        return model
    
    def train_with_generator(self, train_generator, val_generator, epochs=50):
        print(f"\nTraining model for up to {epochs} epochs...")
        
        checkpoint_dir = 'model_checkpoints'
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                filepath=os.path.join(checkpoint_dir, 'best_model.keras'),
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=8,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=4,
                min_lr=1e-6,
                verbose=1
            ),
            keras.callbacks.CSVLogger('training_log.csv'),
            SampleGenerationCallback(self, train_generator, val_generator)
        ]
        
        history = self.model.fit(
            train_generator,
            validation_data=val_generator,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def generate_text(self, seed_text, char_to_idx, idx_to_char, 
                      length=400, temperature=1.0):
        generated = seed_text
        seed = seed_text[-self.sequence_length:].lower()
        
        if len(seed) < self.sequence_length:
            seed = ' ' * (self.sequence_length - len(seed)) + seed
        
        for _ in range(length):
            x = np.zeros((1, self.sequence_length, self.vocab_size))
            for t, char in enumerate(seed):
                if char in char_to_idx:
                    x[0, t, char_to_idx[char]] = 1
            
            predictions = self.model.predict(x, verbose=0)[0]
            predictions = np.asarray(predictions).astype('float64')
            
            predictions = np.log(predictions + 1e-10) / temperature
            exp_preds = np.exp(predictions)
            predictions = exp_preds / np.sum(exp_preds)
            
            next_idx = np.random.choice(len(predictions), p=predictions)
            next_char = idx_to_char[next_idx]
            
            generated += next_char
            seed = seed[1:] + next_char
        
        return generated
    
    def save_model(self, filepath='text_gen_model.keras'):
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='text_gen_model.keras'):
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")

# ============================================================================
# PART 4: CUSTOM CALLBACK FOR MONITORING
# ============================================================================

class SampleGenerationCallback(keras.callbacks.Callback):
    def __init__(self, text_model, train_gen, val_gen, frequency=5):
        super().__init__()
        self.text_model = text_model
        self.train_gen = train_gen
        self.val_gen = val_gen
        self.frequency = frequency
        self.preprocessor = None
    
    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.frequency == 0:
            print("\n" + "="*80)
            print(f"Sample generation at epoch {epoch + 1}:")
            print("="*80)
            
            if self.preprocessor:
                seed = "the sun was shining on the"
                generated = self.text_model.generate_text(
                    seed,
                    self.preprocessor.char_to_idx,
                    self.preprocessor.idx_to_char,
                    length=150,
                    temperature=0.8
                )
                print(generated)
                print("="*80 + "\n")

# ============================================================================
# PART 5: COMPREHENSIVE EVALUATION
# ============================================================================

class ModelEvaluator:
    def __init__(self, model, preprocessor):
        self.model = model
        self.preprocessor = preprocessor
    
    def calculate_perplexity(self, val_generator):
        print("\n" + "="*80)
        print("CALCULATING PERPLEXITY")
        print("="*80)
        
        results = self.model.model.evaluate(val_generator, verbose=1)
        loss = results[0]
        accuracy = results[1]
        perplexity = np.exp(loss)
        
        print(f"\nValidation Loss: {loss:.4f}")
        print(f"Validation Accuracy: {accuracy:.4f}")
        print(f"Perplexity: {perplexity:.2f}")
        return perplexity, accuracy
    
    def generate_samples(self, seed_texts, temperatures=[0.3, 0.7, 1.0]):
        print("\n" + "="*80)
        print("GENERATED TEXT SAMPLES")
        print("="*80)
        
        results = []
        for seed in seed_texts:
            print(f"\n{'='*80}")
            print(f"Seed: '{seed}'")
            print(f"{'='*80}")
            
            for temp in temperatures:
                print(f"\n--- Temperature: {temp} ---")
                generated = self.model.generate_text(
                    seed,
                    self.preprocessor.char_to_idx,
                    self.preprocessor.idx_to_char,
                    length=300,
                    temperature=temp
                )
                print(generated)
                results.append(generated)
        
        return results
    
    def comprehensive_analysis(self, generated_texts):
        print("\n" + "="*80)
        print("COMPREHENSIVE TEXT ANALYSIS")
        print("="*80)
        
        all_words = []
        for text in generated_texts:
            words = re.findall(r'\b\w+\b', text.lower())
            all_words.extend(words)
        
        unique_words = len(set(all_words))
        total_words = len(all_words)
        diversity = unique_words / total_words if total_words > 0 else 0
        
        print(f"\n1. Vocabulary Diversity:")
        print(f"   Unique words: {unique_words}")
        print(f"   Total words: {total_words}")
        print(f"   Diversity score: {diversity:.3f}")
        
        # Average word length
        avg_word_len = np.mean([len(w) for w in all_words]) if all_words else 0
        print(f"\n2. Average word length: {avg_word_len:.2f} characters")
        
        # Sentence structure
        all_text = ' '.join(generated_texts)
        sentences = re.split(r'[.!?]+', all_text)
        sentences = [s.strip() for s in sentences if s.strip()]
        avg_sent_len = np.mean([len(s.split()) for s in sentences]) if sentences else 0
        
        print(f"\n3. Sentence Structure:")
        print(f"   Average sentence length: {avg_sent_len:.2f} words")
        print(f"   Total sentences: {len(sentences)}")
        
        return {
            'diversity': diversity,
            'avg_word_length': avg_word_len,
            'avg_sentence_length': avg_sent_len
        }

# ============================================================================
# PART 6: MAIN EXECUTION
# ============================================================================

def main():
    print("="*80)
    print("TEXT GENERATION MODEL - HIGH ACCURACY TRAINING")
    print("="*80)
    
    # configuration
    SEQUENCE_LENGTH = 40
    BATCH_SIZE = 256
    EPOCHS = 50
    LSTM_UNITS = 256
    NUM_LAYERS = 3
    DROPOUT = 0.3
    STEP = 2                  
    
    print("\nConfiguration:")
    print(f"  Sequence length: {SEQUENCE_LENGTH}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  LSTM units: {LSTM_UNITS}")
    print(f"  Num layers: {NUM_LAYERS}")
    print(f"  Dropout: {DROPOUT}")
    print("="*80)
    
    # Step 1: Enhanced Preprocessing
    print("\n[STEP 1] DATA PREPROCESSING")
    print("-" * 80)
    preprocessor = TextDataPreprocessor(sequence_length=SEQUENCE_LENGTH)
    
    X_indices, y_indices, text = preprocessor.preprocess(
        book_ids=[1342],
        step=STEP
    )
    
    print(f"\nDataset Statistics:")
    print(f"  Sequences: {len(X_indices):,}")
    print(f"  Vocabulary: {preprocessor.vocab_size}")
    
    # Step 2: Create Data Generators
    print("\n[STEP 2] CREATING DATA GENERATORS")
    print("-" * 80)
    split_idx = int(0.9 * len(X_indices))
    
    X_train, X_val = X_indices[:split_idx], X_indices[split_idx:]
    y_train, y_val = y_indices[:split_idx], y_indices[split_idx:]
    
    train_generator = OneHotDataGenerator(
        X_train, y_train,
        preprocessor.vocab_size,
        SEQUENCE_LENGTH,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    
    val_generator = OneHotDataGenerator(
        X_val, y_val,
        preprocessor.vocab_size,
        SEQUENCE_LENGTH,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    
    print(f"Training batches: {len(train_generator)}")
    print(f"Validation batches: {len(val_generator)}")
    
    # Step 3: Build Model
    print("\n[STEP 3] BUILDING MODEL")
    print("-" * 80)
    model = TextGenerationModel(
        vocab_size=preprocessor.vocab_size,
        sequence_length=SEQUENCE_LENGTH
    )
    model.build_model(
        lstm_units=LSTM_UNITS,
        num_layers=NUM_LAYERS,
        dropout_rate=DROPOUT
    )
    
    sample_callback = SampleGenerationCallback(model, train_generator, val_generator)
    sample_callback.preprocessor = preprocessor
    
    # Step 4: Train Model
    print("\n[STEP 4] TRAINING MODEL")
    print("-" * 80)
    history = model.train_with_generator(
        train_generator,
        val_generator,
        epochs=EPOCHS
    )
    
    # Step 5: Evaluation
    print("\n[STEP 5] MODEL EVALUATION")
    print("-" * 80)
    evaluator = ModelEvaluator(model, preprocessor)
    
    perplexity, accuracy = evaluator.calculate_perplexity(val_generator)
    
    seed_texts = [
        "it is a truth universally",
        "she walked into the",
        "the sun was shining"
    ]
    
    generated_samples = evaluator.generate_samples(seed_texts)
    stats = evaluator.comprehensive_analysis(generated_samples)
    
    # Step 6: Save
    print("\n[STEP 6] SAVING MODEL")
    print("-" * 80)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model.save_model(f'model_{timestamp}.keras')
    
    with open(f'preprocessor_{timestamp}.pkl', 'wb') as f:
        pickle.dump(preprocessor, f)
    
    # Final Summary
    print("\n" + "="*80)
    print("TRAINING COMPLETE - FINAL RESULTS")
    print("="*80)
    print(f"Best validation accuracy: {max(history.history['val_accuracy']):.4f}")
    print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
    print(f"Perplexity: {perplexity:.2f}")
    print(f"Text diversity: {stats['diversity']:.3f}")
    print("="*80)
    
    return model, preprocessor, history

if __name__ == "__main__":
    # GPU configuration
    physical_devices = tf.config.list_physical_devices('GPU')
    if physical_devices:
        for device in physical_devices:
            tf.config.experimental.set_memory_growth(device, True)
        print(f"GPU available: {len(physical_devices)} device(s)\n")
    else:
        print("Running on CPU\n")
    
    model, preprocessor, history = main()