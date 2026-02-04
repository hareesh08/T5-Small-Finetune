import pandas as pd
import re
import json
import os
import csv
import yaml
import logging
from tqdm import tqdm
from typing import List, Dict, Tuple, Optional, Any
from difflib import SequenceMatcher
import Levenshtein
from collections import defaultdict
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor


# =============================
# CONFIGURATION
# =============================
class Config:
    """Configuration class to manage all parameters"""

    def __init__(self):
        # Input/Output paths - MODIFY THESE TO YOUR ACTUAL PATHS
        self.input_tsv = r"D:\Python-25\T5-Small-Finetune\C4_200M.tsv-00000-of-00010"
        self.output_dir = r"D:\Python-25\T5-Small-Finetune\processed_annotated"

        # Processing parameters
        self.max_samples = 300_000
        self.max_len = 25
        self.train_size = 150_000
        self.val_frac = 0.05
        self.test_frac = 0.05

        # Filtering parameters
        self.min_sentence_length = 3
        self.max_sentence_length = 50
        self.min_similarity = 0.5
        self.max_similarity = 0.98

        # Balancing parameters
        self.min_samples_per_type = 500
        self.max_samples_per_type = 10000
        self.enable_augmentation = False

        # Parallel processing
        self.batch_size = 1000
        self.num_workers = max(1, mp.cpu_count() - 1)

        # Output formats
        self.output_formats = ["jsonl", "csv"]
        self.save_samples = True

        # Logging
        self.log_dir = "logs"

    def load_from_yaml(self, config_path: str = "config.yaml"):
        """Load configuration from YAML file"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)

            # Update config from YAML
            for key, value in config.items():
                if hasattr(self, key):
                    setattr(self, key, value)

        except FileNotFoundError:
            logging.warning(f"Config file {config_path} not found, using defaults")

    def save_to_yaml(self, config_path: str):
        """Save configuration to YAML file"""
        config_dict = {k: v for k, v in self.__dict__.items()
                       if not k.startswith('_') and not callable(v)}
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)


# =============================
# TEXT CLEANING
# =============================
def clean_text(text):
    """Clean text by normalizing whitespace and punctuation"""
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)  # Normalize whitespace
    text = re.sub(r"\s+([?.!,;:])", r"\1", text)  # Remove space before punctuation
    text = re.sub(r"\s+n't", "n't", text)  # Fix contractions
    text = re.sub(r"\s+'ll", "'ll", text)
    text = re.sub(r"\s+'s", "'s", text)
    text = re.sub(r"\s+'re", "'re", text)
    text = re.sub(r"\s+'ve", "'ve", text)
    return text.strip()


# =============================
# IMPROVED ERROR DETECTOR
# =============================
class ImprovedErrorDetector:
    def __init__(self):
        # Expanded error patterns with comprehensive rules
        self.patterns = {
            'subject_verb_agreement': [
                (r'\b(I|you|we|they)\s+(is|was|has)\b', 'verb_plural'),
                (r'\b(he|she|it|this|that)\s+(are|were|have)\b', 'verb_singular'),
                (r'\b(everyone|everybody|someone|somebody|anyone|anybody|no one|nobody)\s+(are|were|have)\b',
                 'verb_singular'),
            ],
            'article': [
                (r'\b(a)\s+([aeiouAEIOU]\w+)\b', 'a_to_an'),
                (r'\b(an)\s+([^aeiouAEIOU\s]\w+)\b', 'an_to_a'),
            ],
            'plural_singular': [
                (r'\b(many|few|several|both|all)\s+(\w+)(?<!s)\b', 'needs_plural'),
                (r'\b(each|every|a|an|one)\s+(\w+)s\b', 'needs_singular'),
                (r'\b(\w+)s\s+is\b', 'plural_verb_mismatch'),
                (r'\b(\w+)(?<!s)\s+are\b', 'singular_verb_mismatch'),
            ],
            'tense': [
                (r'\b(go|goes)\s+.*\s+(yesterday|last\s+\w+|ago)\b', 'past_required'),
                (r'\b(went|did)\s+.*\s+(tomorrow|next\s+\w+)\b', 'future_required'),
            ],
            'preposition': [
                (r'\b(at|on)\s+(the\s+)?morning\b', 'time_preposition'),
                (r'\b(in)\s+Monday\b', 'day_preposition'),
                (r'\blisten\s+music\b', 'missing_to'),
            ],
            'spelling': [
                (r'\b(recieve|recieved|recieves)\b', 'receive_family'),
                (r'\b(occured|occuring)\b', 'occur_family'),
                (r'\b(seperate|seperately)\b', 'separate_family'),
            ],
            'word_form': [
                (r'\b(quick|slow|careful)\s+(walk|run|move)\b', 'adverb_needed'),
                (r'\b(more|most)\s+(good|bad)\b', 'irregular_comparative'),
            ],
            'missing_word': [
                (r'\bI\s+going\b', 'missing_auxiliary'),
                (r'\bShe\s+happy\b', 'missing_verb'),
            ],
        }

        # Common spelling corrections
        self.spelling_corrections = {
            'recieve': 'receive', 'recieved': 'received', 'occured': 'occurred',
            'seperate': 'separate', 'definately': 'definitely', 'arguement': 'argument',
        }

        # Performance cache
        self._cache = {}

    def find_word_level_differences(self, src: str, tgt: str) -> List[Dict]:
        """Find differences at word level for better accuracy"""
        src_words = src.split()
        tgt_words = tgt.split()

        matcher = SequenceMatcher(None, src_words, tgt_words)
        differences = []

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag != 'equal':
                differences.append({
                    'operation': tag,  # 'replace', 'delete', 'insert'
                    'src_words': src_words[i1:i2],
                    'tgt_words': tgt_words[j1:j2],
                    'src_indices': (i1, i2),
                    'tgt_indices': (j1, j2),
                })

        return differences

    def classify_error_advanced(self, diff: Dict) -> str:
        """Advanced error classification with context awareness"""
        src_words = diff['src_words']
        tgt_words = diff['tgt_words']
        operation = diff['operation']

        # Handle different operation types
        if operation == 'delete':
            return 'extra_word'
        elif operation == 'insert':
            return 'missing_word'

        # For replacements
        if len(src_words) == 1 and len(tgt_words) == 1:
            src_word = src_words[0].lower()
            tgt_word = tgt_words[0].lower()

            # Check spelling with edit distance
            if Levenshtein.distance(src_word, tgt_word) <= 2 and src_word != tgt_word:
                if src_word in self.spelling_corrections:
                    return 'spelling'
                return 'spelling'

            # Check subject-verb agreement
            verb_pairs = {
                ('is', 'are'), ('are', 'is'), ('was', 'were'), ('were', 'was'),
                ('has', 'have'), ('have', 'has'), ('does', 'do'), ('do', 'does')
            }
            if (src_word, tgt_word) in verb_pairs:
                return 'subject_verb_agreement'

            # Check articles
            if {src_word, tgt_word} & {'a', 'an', 'the'}:
                return 'article'

            # Check prepositions
            prepositions = {'at', 'in', 'on', 'to', 'for', 'with', 'by', 'of', 'from'}
            if src_word in prepositions or tgt_word in prepositions:
                return 'preposition'

            # Check tense changes
            if self._is_tense_change(src_word, tgt_word):
                return 'tense'

            # Check plural/singular
            if (src_word.endswith('s') and not tgt_word.endswith('s')) or \
                    (not src_word.endswith('s') and tgt_word.endswith('s')):
                return 'plural_singular'

            # Check word form (adjective vs adverb)
            if src_word.endswith('ly') or tgt_word.endswith('ly'):
                return 'word_form'

        return 'other'

    def _is_tense_change(self, src: str, tgt: str) -> bool:
        """Check if change is a tense modification"""
        tense_groups = [
            {'go', 'went', 'gone', 'going'},
            {'do', 'did', 'done', 'doing'},
            {'have', 'had', 'has', 'having'},
            {'see', 'saw', 'seen', 'seeing'},
        ]

        for group in tense_groups:
            if src.lower() in group and tgt.lower() in group:
                return True
        return False

    def detect_errors(self, src: str, tgt: str) -> List[Dict]:
        """Detect all errors with improved accuracy"""
        cache_key = f"{src}|||{tgt}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        differences = self.find_word_level_differences(src, tgt)
        errors = []

        for diff in differences:
            error_type = self.classify_error_advanced(diff)

            errors.append({
                'error_span': ' '.join(diff['src_words']),
                'correction': ' '.join(diff['tgt_words']),
                'error_type': error_type,
                'operation': diff['operation'],
                'position': diff['src_indices'][0],
            })

        # Validate error classifications
        errors = [e for e in errors if self.validate_error_classification(src, tgt, e)]

        # Cache result
        self._cache[cache_key] = errors
        return errors

    def validate_error_classification(self, src: str, tgt: str, error_info: Dict) -> bool:
        """Validate that error classification makes sense"""
        src_lower = src.lower()
        error_span = error_info['error_span'].lower()

        # Ensure the error span actually appears in source
        if error_span not in src_lower:
            return False

        # Check if replacement makes sense
        if error_info['operation'] == 'replace':
            correction = error_info['correction'].lower()
            similarity = SequenceMatcher(None, error_span, correction).ratio()
            if similarity < 0.3:  # Too different might be wrong classification
                return False

        return True

    def get_primary_error(self, errors: List[Dict]) -> Tuple[Optional[str], Optional[str]]:
        """Get the most significant error"""
        if not errors:
            return None, None

        # Priority ranking
        priority = {
            'subject_verb_agreement': 1,
            'tense': 2,
            'spelling': 3,
            'article': 4,
            'plural_singular': 5,
            'preposition': 6,
            'word_form': 7,
            'missing_word': 8,
            'extra_word': 9,
            'other': 10
        }

        primary = min(errors, key=lambda x: priority.get(x['error_type'], 99))
        return primary['error_span'], primary['error_type']


# =============================
# DATA QUALITY FILTER
# =============================
class DataQualityFilter:
    """Enhanced filtering for better data quality"""

    @staticmethod
    def is_valid_sentence(text: str, min_length: int = 3, max_length: int = 50) -> bool:
        """Check if sentence is valid for training"""
        words = text.split()
        if len(words) < min_length or len(words) > max_length:
            return False

        if any(char in text for char in ['@', '#', '$', '%', '^', '&', '*', '|', '\\']):
            return False

        if re.search(r'http[s]?://|www\.', text):
            return False

        if sum(c.isdigit() for c in text) / len(text) > 0.3:
            return False

        return True

    @staticmethod
    def is_meaningful_correction(src: str, tgt: str, min_similarity: float = 0.5, max_similarity: float = 0.98) -> bool:
        """Check if the correction is meaningful"""
        if src.replace('.', '').replace(',', '').strip() == tgt.replace('.', '').replace(',', '').strip():
            return False

        similarity = SequenceMatcher(None, src, tgt).ratio()
        if similarity < min_similarity or similarity > max_similarity:
            return False

        return True

    @staticmethod
    def is_grammar_only_correction(src: str, tgt: str, error_detector: ImprovedErrorDetector) -> bool:
        """Check if this is a grammar-only correction"""
        if not src or not tgt or src == tgt:
            return False

        src_words = src.split()
        tgt_words = tgt.split()

        if len(src_words) < 3 or len(src_words) > 50:
            return False
        if len(tgt_words) < 3 or len(tgt_words) > 50:
            return False

        src_lower = src.lower()
        tgt_lower = tgt.lower()

        # Check for proper noun changes
        proper_nouns_src = re.findall(r'\b[A-Z][a-z]+\b', src)
        proper_nouns_tgt = re.findall(r'\b[A-Z][a-z]+\b', tgt)

        if proper_nouns_src and proper_nouns_tgt:
            if set(proper_nouns_src) != set(proper_nouns_tgt):
                src_clean = re.sub(r'\b(A|An|The)\s+', '', src)
                tgt_clean = re.sub(r'\b(A|An|The)\s+', '', tgt)
                if src_clean != tgt_clean:
                    return False

        # Check for rewrites
        src_tokens = set(src_lower.split())
        tgt_tokens = set(tgt_lower.split())
        intersection = src_tokens.intersection(tgt_tokens)
        union = src_tokens.union(tgt_tokens)

        if len(union) > 0 and (len(intersection) / len(union)) < 0.6:
            return False

        # Check if we can identify an error
        errors = error_detector.detect_errors(src, tgt)
        if not errors:
            return False

        return True

    @staticmethod
    def remove_duplicates(data: List[Dict]) -> List[Dict]:
        """Remove duplicate examples"""
        seen = set()
        unique_data = []

        for item in data:
            key = f"{item['input'].lower().strip()}_{item['output'].lower().strip()}"
            if key not in seen:
                seen.add(key)
                unique_data.append(item)

        return unique_data


# =============================
# PARALLEL PROCESSOR
# =============================
class ParallelProcessor:
    """Handle parallel processing of data"""

    def __init__(self, num_workers: int = None):
        self.num_workers = num_workers or max(1, mp.cpu_count() - 1)

    def batch_process(self, data: List[Dict], process_func, batch_size: int = 1000) -> List[Dict]:
        """Process data in batches for better performance"""
        results = []
        batches = [data[i:i + batch_size] for i in range(0, len(data), batch_size)]

        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            future_to_batch = {
                executor.submit(self._process_batch, batch, process_func): batch
                for batch in batches
            }

            for future in tqdm(future_to_batch, desc="Processing batches"):
                try:
                    batch_result = future.result()
                    results.extend(batch_result)
                except Exception as e:
                    logging.error(f"Error processing batch: {e}")
                    continue

        return results

    def _process_batch(self, batch: List[Dict], process_func) -> List[Dict]:
        """Process a single batch"""
        batch_results = []
        for item in batch:
            try:
                processed = process_func(item)
                if processed:
                    batch_results.append(processed)
            except Exception as e:
                logging.debug(f"Error processing item: {e}")
                continue
        return batch_results


# =============================
# LOGGING SETUP
# =============================
def setup_logging(log_dir: str = "logs") -> logging.Logger:
    """Setup comprehensive logging"""
    os.makedirs(log_dir, exist_ok=True)

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    file_handler = logging.FileHandler(
        os.path.join(log_dir, 'processing.log'),
        encoding='utf-8'
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    return root_logger


# =============================
# DATA LOADING FROM TSV
# =============================
def load_tsv_data(config: Config) -> pd.DataFrame:
    """Load raw data from TSV file"""
    logging.info(f"Loading TSV data from {config.input_tsv}...")

    try:
        df = pd.read_csv(
            config.input_tsv,
            sep="\t",
            names=["input", "label"],
            nrows=config.max_samples,
            encoding="utf-8",
            engine="python",
            quoting=csv.QUOTE_NONE,
            on_bad_lines="skip"
        )

        logging.info(f"Loaded {df.shape[0]} samples")

        # Clean text
        df["input"] = df["input"].apply(clean_text)
        df["label"] = df["label"].apply(clean_text)

        # Remove empty rows
        df = df.dropna()
        df = df[(df["input"].str.strip() != "") & (df["label"].str.strip() != "")]

        logging.info(f"After cleaning: {df.shape[0]} samples")

        return df

    except FileNotFoundError as e:
        logging.error(f"File not found: {config.input_tsv}")
        logging.error("Please check the path in the Config class")
        raise e


# =============================
# PROCESSING PIPELINE
# =============================
def process_pipeline(config: Config):
    """Main processing pipeline from TSV to annotated JSONL"""
    logger = logging.getLogger(__name__)

    # Initialize components
    error_detector = ImprovedErrorDetector()
    quality_filter = DataQualityFilter()
    parallel_processor = ParallelProcessor(config.num_workers)

    # Step 1: Load TSV data
    logger.info("=" * 60)
    logger.info("Step 1: Loading TSV data")
    logger.info("=" * 60)

    df = load_tsv_data(config)

    if len(df) == 0:
        logger.error("No data loaded! Check your TSV file and path.")
        return

    # Step 2: Apply grammar-only filtering
    logger.info("\n" + "=" * 60)
    logger.info("Step 2: Applying grammar-only filtering")
    logger.info("=" * 60)

    valid_indices = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Filtering grammar-only corrections"):
        if quality_filter.is_grammar_only_correction(
                row["input"], row["label"], error_detector
        ):
            valid_indices.append(idx)

    df_filtered = df.loc[valid_indices].reset_index(drop=True)
    logger.info(f"After filtering: {df_filtered.shape[0]} samples")

    if len(df_filtered) == 0:
        logger.error("No valid samples found after filtering!")
        return

    # Step 3: Process for annotations
    logger.info("\n" + "=" * 60)
    logger.info("Step 3: Processing for error annotations")
    logger.info("=" * 60)

    def process_item(item):
        try:
            src = item['input']
            tgt = item['label']

            # Additional quality checks
            if not quality_filter.is_valid_sentence(src, config.min_sentence_length, config.max_sentence_length):
                return None

            if not quality_filter.is_meaningful_correction(src, tgt, config.min_similarity, config.max_similarity):
                return None

            # Detect errors
            errors = error_detector.detect_errors(src, tgt)

            if not errors:
                return None

            # Get primary error
            error_span, error_type = error_detector.get_primary_error(errors)

            if error_span and error_type:
                return {
                    "input": src,
                    "output": tgt,
                    "error_span": error_span,
                    "error_type": error_type,
                    "num_errors": len(errors),
                    "all_errors": errors
                }

        except Exception as e:
            logging.debug(f"Error processing item: {e}")

        return None

    # Convert to list of dicts
    data_list = df_filtered.to_dict('records')

    # Process in parallel
    annotated_data = parallel_processor.batch_process(
        data_list,
        process_item,
        batch_size=config.batch_size
    )

    logger.info(f"Successfully annotated {len(annotated_data)} examples")

    # Step 4: Remove duplicates
    logger.info("\n" + "=" * 60)
    logger.info("Step 4: Removing duplicates")
    logger.info("=" * 60)

    annotated_data = quality_filter.remove_duplicates(annotated_data)
    logger.info(f"After deduplication: {len(annotated_data)} examples")

    # Step 5: Convert to DataFrame and balance
    logger.info("\n" + "=" * 60)
    logger.info("Step 5: Balancing dataset")
    logger.info("=" * 60)

    df_annotated = pd.DataFrame(annotated_data)

    # Balance dataset by error type
    balanced_dfs = []
    error_counts = df_annotated['error_type'].value_counts()
    logger.info(f"Original error distribution: {dict(error_counts)}")

    for error_type in error_counts.index:
        error_df = df_annotated[df_annotated['error_type'] == error_type]
        n_samples = len(error_df)

        if n_samples > config.max_samples_per_type:
            error_df = error_df.sample(n=config.max_samples_per_type, random_state=42)
            logger.debug(f"Undersampled {error_type} from {n_samples} to {config.max_samples_per_type}")
        elif n_samples < config.min_samples_per_type:
            # Keep all if below minimum (or oversample if augmentation enabled)
            if config.enable_augmentation and n_samples > 0:
                oversample_needed = config.min_samples_per_type - n_samples
                oversampled = error_df.sample(n=oversample_needed, replace=True, random_state=42)
                error_df = pd.concat([error_df, oversampled], ignore_index=True)
                logger.debug(f"Oversampled {error_type} from {n_samples} to {len(error_df)}")

        balanced_dfs.append(error_df)

    balanced_df = pd.concat(balanced_dfs, ignore_index=True)
    balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Limit to train_size if specified
    if config.train_size and len(balanced_df) > config.train_size:
        balanced_df = balanced_df.head(config.train_size)

    logger.info(f"Balanced dataset: {len(balanced_df)} examples")

    # Step 6: Split into train/val/test
    logger.info("\n" + "=" * 60)
    logger.info("Step 6: Creating train/val/test splits")
    logger.info("=" * 60)

    val_size = int(len(balanced_df) * config.val_frac)
    test_size = int(len(balanced_df) * config.test_frac)
    train_size = len(balanced_df) - val_size - test_size

    train_df = balanced_df.iloc[:train_size]
    val_df = balanced_df.iloc[train_size:train_size + val_size]
    test_df = balanced_df.iloc[train_size + val_size:]

    logger.info(f"\nDataset splits:")
    logger.info(f"  Train: {len(train_df)}")
    logger.info(f"  Val:   {len(val_df)}")
    logger.info(f"  Test:  {len(test_df)}")

    # Step 7: Save datasets
    logger.info("\n" + "=" * 60)
    logger.info("Step 7: Saving datasets")
    logger.info("=" * 60)

    os.makedirs(config.output_dir, exist_ok=True)

    def save_split(df, name):
        # Save annotated JSONL
        jsonl_path = os.path.join(config.output_dir, f"{name}.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Saving {name}"):
                entry = {
                    "input": row["input"],
                    "output": row["output"],
                    "error_span": row["error_span"],
                    "error_type": row["error_type"]
                }
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        logger.info(f"✓ Saved {jsonl_path} ({len(df)} samples)")

        # Save CSV if requested
        if "csv" in config.output_formats:
            csv_path = os.path.join(config.output_dir, f"{name}.csv")
            df[['input', 'output', 'error_span', 'error_type']].to_csv(
                csv_path, index=False, encoding='utf-8'
            )
            logger.info(f"✓ Saved {csv_path}")

        # Save T5 format
        t5_path = os.path.join(config.output_dir, f"t5_{name}.jsonl")
        with open(t5_path, "w", encoding="utf-8") as f:
            for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Saving T5 {name}"):
                f.write(json.dumps({
                    "input": "grammar: " + row["input"],
                    "target": row["output"]
                }, ensure_ascii=False) + "\n")
        logger.info(f"✓ Saved {t5_path}")

    save_split(train_df, "train")
    save_split(val_df, "val")
    save_split(test_df, "test")

    # Step 8: Generate statistics
    logger.info("\n" + "=" * 60)
    logger.info("Step 8: Generating statistics")
    logger.info("=" * 60)

    generate_statistics(balanced_df, config)

    # Step 9: Save sample annotations
    if config.save_samples:
        logger.info("\n" + "=" * 60)
        logger.info("Step 9: Saving sample annotations")
        logger.info("=" * 60)

        save_sample_annotations(balanced_df, config)

    logger.info(f"\n{'=' * 60}")
    logger.info("✅ PROCESSING COMPLETE!")
    logger.info(f"{'=' * 60}")
    logger.info(f"All files saved to: {config.output_dir}")
    logger.info(f"Check the 'logs' directory for detailed processing log")


# =============================
# STATISTICS GENERATION
# =============================
def generate_statistics(df: pd.DataFrame, config: Config):
    """Generate comprehensive statistics"""
    logger = logging.getLogger(__name__)

    error_dist = df['error_type'].value_counts().to_dict()

    stats = {
        "dataset_info": {
            "total_examples": len(df),
            "avg_input_length": float(df['input'].str.split().str.len().mean()),
            "avg_output_length": float(df['output'].str.split().str.len().mean()),
            "avg_errors_per_example": float(df['num_errors'].mean()),
        },
        "error_distribution": error_dist,
        "error_percentages": {k: v / len(df) * 100 for k, v in error_dist.items()},
        "config": {
            "max_samples": config.max_samples,
            "train_size": config.train_size,
            "val_frac": config.val_frac,
            "test_frac": config.test_frac,
        }
    }

    stats_path = os.path.join(config.output_dir, "dataset_statistics.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    logger.info("\nDataset Statistics:")
    logger.info(f"  Total examples: {stats['dataset_info']['total_examples']:,}")
    logger.info(f"  Avg input length: {stats['dataset_info']['avg_input_length']:.1f} words")
    logger.info(f"  Avg errors per example: {stats['dataset_info']['avg_errors_per_example']:.2f}")

    logger.info("\nError Type Distribution:")
    for error_type, count in sorted(error_dist.items(), key=lambda x: x[1], reverse=True):
        pct = stats['error_percentages'][error_type]
        logger.info(f"  {error_type:25s}: {count:6,} ({pct:5.1f}%)")

    logger.info(f"\nStatistics saved to: {stats_path}")


# =============================
# SAMPLE ANNOTATIONS
# =============================
def save_sample_annotations(df: pd.DataFrame, config: Config):
    """Save sample annotations for verification"""
    sample_examples = []

    # Get samples from each error type
    for error_type in df['error_type'].unique():
        type_samples = df[df['error_type'] == error_type].head(3)
        for _, row in type_samples.iterrows():
            sample_examples.append({
                "input": row["input"],
                "output": row["output"],
                "error_span": row["error_span"],
                "error_type": row["error_type"]
            })

    samples_path = os.path.join(config.output_dir, "sample_annotations.json")
    with open(samples_path, "w", encoding="utf-8") as f:
        json.dump(sample_examples, f, indent=2, ensure_ascii=False)

    logging.info(f"✓ Saved sample annotations to {samples_path}")


# =============================
# MAIN FUNCTION
# =============================
def main():
    """Main function"""
    # Load configuration
    config = Config()

    # You can modify these paths directly in the code or create a config.yaml file
    # config.input_tsv = "your/path/to/data.tsv"
    # config.output_dir = "your/path/to/output"

    # Try to load from config file (optional)
    config.load_from_yaml()

    # Setup logging
    logger = setup_logging(config.log_dir)

    logger.info("=" * 60)
    logger.info("GEC Dataset Processing Pipeline - TSV to Annotated JSONL")
    logger.info("=" * 60)
    logger.info(f"Input TSV: {config.input_tsv}")
    logger.info(f"Output Directory: {config.output_dir}")
    logger.info(f"Max Samples: {config.max_samples}")
    logger.info(f"Workers: {config.num_workers}")
    logger.info(f"Batch Size: {config.batch_size}")
    logger.info("=" * 60)

    try:
        # Run processing pipeline
        process_pipeline(config)

        # Save configuration used
        config_path = os.path.join(config.output_dir, "processing_config.yaml")
        config.save_to_yaml(config_path)
        logger.info(f"\nConfiguration saved to: {config_path}")

    except FileNotFoundError as e:
        logger.error(f"\n❌ ERROR: File not found!")
        logger.error(f"Please check the TSV file path: {config.input_tsv}")
        logger.error("Update the 'input_tsv' variable in the Config class")

    except Exception as e:
        logger.error(f"\n❌ ERROR in processing pipeline: {e}", exc_info=True)
        raise


# =============================
# DEPENDENCY CHECK
# =============================
def check_dependencies():
    """Check and install dependencies if needed"""
    required_packages = {
        'python-Levenshtein': 'Levenshtein',
        'PyYAML': 'yaml'
    }

    for package, import_name in required_packages.items():
        try:
            __import__(import_name)
        except ImportError:
            print(f"Installing {package}...")
            import subprocess
            subprocess.check_call(["pip", "install", package])
            print(f"Successfully installed {package}")


if __name__ == "__main__":
    # Check dependencies
    check_dependencies()

    # Run main processing
    main()