import pandas as pd
import re
import json
import os
import yaml
import logging
from tqdm import tqdm
from typing import List, Dict, Tuple, Optional, Any
from difflib import SequenceMatcher
import Levenshtein
from collections import Counter, defaultdict
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor


class ImprovedErrorDetector:
    def __init__(self, config: Dict[str, Any] = None):
        # Load configuration if provided
        self.config = config or {}

        # Expanded error patterns with more comprehensive rules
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
                (r'\b(a|an)\s+(unique|university|European|one)\b', 'special_article'),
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
                (r'\b(will|shall)\s+.*\s+(yesterday|last\s+\w+)\b', 'past_required'),
            ],
            'preposition': [
                (r'\b(at|on)\s+(the\s+)?morning\b', 'time_preposition'),
                (r'\b(at|on)\s+(the\s+)?night\b', 'time_preposition'),
                (r'\b(in)\s+Monday\b', 'day_preposition'),
                (r'\blisten\s+music\b', 'missing_to'),
                (r'\bdepends\s+the\b', 'missing_on'),
            ],
            'spelling': [
                (r'\b(recieve|recieved|recieves)\b', 'receive_family'),
                (r'\b(occured|occuring)\b', 'occur_family'),
                (r'\b(seperate|seperately)\b', 'separate_family'),
                (r'\b(definately|defiantly)\b', 'definitely'),
            ],
            'word_form': [
                (r'\b(quick|slow|careful)\s+(walk|run|move)\b', 'adverb_needed'),
                (r'\b(more|most)\s+(good|bad)\b', 'irregular_comparative'),
            ],
            'missing_word': [
                (r'\bI\s+going\b', 'missing_auxiliary'),
                (r'\bShe\s+happy\b', 'missing_verb'),
            ],
            'word_order': [
                (r'\balways\s+(is|are|was|were)\b', 'adverb_position'),
            ]
        }

        # Add context-aware patterns
        self.add_context_aware_patterns()

        # Common spelling corrections
        self.spelling_corrections = {
            'recieve': 'receive', 'recieved': 'received', 'occured': 'occurred',
            'seperate': 'separate', 'definately': 'definitely', 'arguement': 'argument',
            'untill': 'until', 'speach': 'speech', 'goverment': 'government',
        }

        # Performance cache
        self._cache = {}

    def add_context_aware_patterns(self):
        """Add patterns that consider sentence context"""
        self.patterns.update({
            'conditional_sentences': [
                (r'\bif\s+I\s+(was|were)\b', 'conditional_mood'),
                (r'\bI\s+wish\s+I\s+(was|were)\b', 'subjunctive_mood'),
            ],
            'comparative_superlative': [
                (r'\bmore\s+(\w+er)\b', 'redundant_comparative'),
                (r'\bmost\s+(\w+est)\b', 'redundant_superlative'),
            ],
            'countable_uncountable': [
                (r'\bmany\s+(information|advice|news)\b', 'uncountable_noun'),
                (r'\bmuch\s+(book|car|idea)s\b', 'countable_noun'),
            ]
        })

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

    def classify_error_advanced(self, diff: Dict, src_sentence: str) -> str:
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
                # Check if it's a known spelling error
                if src_word in self.spelling_corrections:
                    return 'spelling'
                # Check if it's a typo (similar characters)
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

        # Multi-word replacements
        if len(src_words) > 1 or len(tgt_words) > 1:
            combined_src = ' '.join(src_words)
            combined_tgt = ' '.join(tgt_words)

            # Check for phrase-level errors
            if any(word in ['is', 'are', 'was', 'were'] for word in src_words + tgt_words):
                return 'subject_verb_agreement'

            return 'word_order'

        return 'other'

    def _is_tense_change(self, src: str, tgt: str) -> bool:
        """Check if change is a tense modification"""
        tense_groups = [
            {'go', 'went', 'gone', 'going'},
            {'do', 'did', 'done', 'doing'},
            {'have', 'had', 'has', 'having'},
            {'see', 'saw', 'seen', 'seeing'},
            {'make', 'made', 'making'},
            {'take', 'took', 'taken', 'taking'},
        ]

        for group in tense_groups:
            if src.lower() in group and tgt.lower() in group:
                return True
        return False

    def detect_errors(self, src: str, tgt: str) -> List[Dict]:
        """Detect all errors with improved accuracy"""
        # Check cache for performance
        cache_key = f"{src}|||{tgt}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        differences = self.find_word_level_differences(src, tgt)
        errors = []

        for diff in differences:
            error_type = self.classify_error_advanced(diff, src)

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
        # Check if correction actually fixes the error
        src_lower = src.lower()
        tgt_lower = tgt.lower()
        error_span = error_info['error_span'].lower()
        correction = error_info['correction'].lower()

        # Ensure the error span actually appears in source
        if error_span not in src_lower:
            return False

        # Check if replacement makes sense
        if error_info['operation'] == 'replace':
            # Calculate similarity between original and correction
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
            'word_order': 10,
            'other': 11
        }

        primary = min(errors, key=lambda x: priority.get(x['error_type'], 99))
        return primary['error_span'], primary['error_type']


class DataQualityFilter:
    """Enhanced filtering for better data quality"""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}

    @staticmethod
    def is_valid_sentence(text: str) -> bool:
        """Check if sentence is valid for training"""
        # Remove sentences that are too short or too long
        word_count = len(text.split())
        if word_count < 3 or word_count > 50:
            return False

        # Remove sentences with unusual characters
        if any(char in text for char in ['@', '#', '$', '%', '^', '&', '*', '|', '\\']):
            return False

        # Remove URLs
        if re.search(r'http[s]?://|www\.', text):
            return False

        # Remove sentences that are mostly numbers
        if sum(c.isdigit() for c in text) / len(text) > 0.3:
            return False

        return True

    @staticmethod
    def is_meaningful_correction(src: str, tgt: str) -> bool:
        """Check if the correction is meaningful"""
        # Too similar (only punctuation changed)
        if src.replace('.', '').replace(',', '').strip() == tgt.replace('.', '').replace(',', '').strip():
            return False

        # Calculate edit distance ratio
        similarity = SequenceMatcher(None, src, tgt).ratio()

        # Should be similar but not identical
        if similarity < 0.5 or similarity > 0.98:
            return False

        return True

    @staticmethod
    def remove_duplicates(data: List[Dict]) -> List[Dict]:
        """Remove duplicate examples"""
        seen = set()
        unique_data = []

        for item in data:
            # Create hash from input
            key = item['input'].lower().strip()
            if key not in seen:
                seen.add(key)
                unique_data.append(item)

        return unique_data


class DataAugmenter:
    """Augment data for rare error types"""

    @staticmethod
    def augment_sentence(sentence: str, error_type: str) -> List[str]:
        """Create variations of a sentence with the same error type"""
        augmented = []

        if error_type == 'subject_verb_agreement':
            # Change subject to create new examples
            subjects = ['I', 'you', 'he', 'she', 'we', 'they']
            for subj in subjects:
                # Simple pattern-based replacement
                augmented_sent = re.sub(r'\b(I|you|he|she|we|they)\b', subj, sentence, count=1)
                augmented.append(augmented_sent)

        return augmented


class ParallelProcessor:
    """Handle parallel processing of data"""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.num_workers = self.config.get('num_workers', mp.cpu_count())

    def batch_process_data(self, data: List[Dict], process_func, batch_size: int = 1000) -> List[Dict]:
        """Process data in batches for better performance"""
        results = []

        # Split data into batches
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

    def stream_process_data(self, input_path: str, output_path: str, process_func):
        """Process data in streaming fashion to handle large files"""
        processed_count = 0
        skipped_count = 0

        with open(input_path, 'r', encoding='utf-8') as infile, \
                open(output_path, 'w', encoding='utf-8') as outfile:

            for line in tqdm(infile, desc="Stream processing"):
                try:
                    item = json.loads(line)
                    processed = process_func(item)
                    if processed:
                        outfile.write(json.dumps(processed, ensure_ascii=False) + '\n')
                        processed_count += 1
                    else:
                        skipped_count += 1
                except Exception as e:
                    logging.debug(f"Error processing line: {e}")
                    skipped_count += 1

        return processed_count, skipped_count


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        logging.warning(f"Config file {config_path} not found, using defaults")
        config = {}

    # Set defaults if not specified
    defaults = {
        'processing': {
            'max_samples': 100000,
            'min_sentence_length': 3,
            'max_sentence_length': 50,
            'batch_size': 1000,
            'num_workers': mp.cpu_count()
        },
        'filtering': {
            'min_similarity': 0.5,
            'max_similarity': 0.98,
            'remove_urls': True,
            'remove_special_chars': True
        },
        'balancing': {
            'min_samples_per_type': 500,
            'max_samples_per_type': 10000,
            'enable_augmentation': False,
            'augmentation_factor': 2
        },
        'output': {
            'formats': ["jsonl", "csv", "json"],
            'include_detailed_errors': False,
            'save_samples': True
        }
    }

    # Merge defaults with loaded config
    for section, default_values in defaults.items():
        if section not in config:
            config[section] = default_values
        else:
            for key, value in default_values.items():
                if key not in config[section]:
                    config[section][key] = value

    return config


def setup_logging(log_dir: str = "logs"):
    """Setup comprehensive logging"""
    os.makedirs(log_dir, exist_ok=True)

    # Create formatters
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # File handler for detailed logs
    file_handler = logging.FileHandler(
        os.path.join(log_dir, 'processing.log'),
        encoding='utf-8'
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    # Console handler for progress info
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    return root_logger


def load_raw_data(input_path: str, max_samples: int = None, streaming: bool = False) -> List[Dict]:
    """Load and initially filter raw data"""
    logger = logging.getLogger(__name__)

    if streaming:
        # Return a generator for streaming processing
        def stream_generator():
            with open(input_path, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if max_samples and i >= max_samples:
                        break
                    try:
                        item = json.loads(line)
                        if 'input' in item and 'output' in item:
                            # Rename output to target for consistency
                            item['target'] = item['output']
                            yield item
                    except json.JSONDecodeError:
                        continue

        return stream_generator()

    logger.info("Loading raw data in memory...")
    data = []

    with open(input_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(tqdm(f, desc="Loading data")):
            if max_samples and i >= max_samples:
                break

            try:
                item = json.loads(line)
                # Basic validation
                if 'input' in item and 'output' in item:
                    # Rename output to target for consistency
                    item['target'] = item['output']
                    data.append(item)
            except json.JSONDecodeError:
                continue

    logger.info(f"Loaded {len(data)} raw examples")
    return data


def balance_error_types(df: pd.DataFrame, min_samples: int = 500,
                        max_samples: int = 10000, enable_augmentation: bool = False) -> pd.DataFrame:
    """Balance dataset by error type with optional augmentation"""
    logger = logging.getLogger(__name__)

    error_counts = df['error_type'].value_counts()
    logger.info(f"Original error distribution: {dict(error_counts)}")

    balanced_dfs = []
    augmenter = DataAugmenter()

    for error_type in error_counts.index:
        error_df = df[df['error_type'] == error_type]
        n_samples = len(error_df)

        # Undersample if too many
        if n_samples > max_samples:
            error_df = error_df.sample(n=max_samples, random_state=42)
            logger.debug(f"Undersampled {error_type} from {n_samples} to {max_samples}")

        # Handle too few samples
        elif n_samples < min_samples and enable_augmentation:
            logger.info(f"Augmenting {error_type} ({n_samples} samples)")

            # Calculate how many augmented samples needed
            needed = min_samples - n_samples

            # Augment existing samples
            augmented_samples = []
            for _, row in error_df.iterrows():
                augmented = augmenter.augment_sentence(row['input'], error_type)
                for aug_sent in augmented:
                    if len(augmented_samples) >= needed:
                        break
                    # Create new entry with augmented sentence
                    new_row = row.copy()
                    new_row['input'] = aug_sent
                    # Modify output accordingly (simple approach)
                    if error_type == 'subject_verb_agreement':
                        # This would need more sophisticated handling
                        # For now, just copy the original
                        pass
                    augmented_samples.append(new_row)

            # Add augmented samples
            if augmented_samples:
                augmented_df = pd.DataFrame(augmented_samples)
                error_df = pd.concat([error_df, augmented_df], ignore_index=True)
                logger.info(f"Added {len(augmented_samples)} augmented samples for {error_type}")

        balanced_dfs.append(error_df)

    # Combine and shuffle
    balanced_df = pd.concat(balanced_dfs, ignore_index=True)
    balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

    logger.info(f"Balanced dataset size: {len(balanced_df)}")
    return balanced_df


def stratified_sample_by_error_type(df: pd.DataFrame, n_per_type: int = 1000) -> pd.DataFrame:
    """Stratified sampling ensuring all error types are represented"""
    samples = []

    for error_type in df['error_type'].unique():
        type_df = df[df['error_type'] == error_type]

        if len(type_df) >= n_per_type:
            sampled = type_df.sample(n=n_per_type, random_state=42)
        else:
            sampled = type_df
            # Oversample with augmentation if needed
            remaining = n_per_type - len(type_df)
            if remaining > 0:
                augmented = type_df.sample(n=remaining, replace=True, random_state=42)
                sampled = pd.concat([sampled, augmented])

        samples.append(sampled)

    return pd.concat(samples, ignore_index=True).sample(frac=1, random_state=42)


def save_datasets(train_df: pd.DataFrame, val_df: pd.DataFrame,
                  test_df: pd.DataFrame, output_dir: str, config: Dict[str, Any]):
    """Save all dataset splits"""
    logger = logging.getLogger(__name__)

    def save_split(df, filename):
        output_formats = config['output'].get('formats', ['jsonl', 'csv', 'json'])

        if 'jsonl' in output_formats:
            # JSONL format (clean - no all_errors field)
            jsonl_path = os.path.join(output_dir, f"{filename}.jsonl")
            with open(jsonl_path, "w", encoding="utf-8") as f:
                for _, row in df.iterrows():
                    entry = {
                        "input": row["input"],
                        "output": row["output"],
                        "error_span": row["error_span"],
                        "error_type": row["error_type"]
                    }
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            logger.debug(f"Saved {jsonl_path}")

        if 'csv' in output_formats:
            # CSV format
            csv_path = os.path.join(output_dir, f"{filename}.csv")
            df[['input', 'output', 'error_span', 'error_type']].to_csv(
                csv_path, index=False, encoding='utf-8'
            )
            logger.debug(f"Saved {csv_path}")

        if 'json' in output_formats:
            # Detailed JSON (with all errors if requested)
            json_path = os.path.join(output_dir, f"{filename}.json")
            if config['output'].get('include_detailed_errors', False):
                df.to_json(json_path, orient="records", indent=2)
            else:
                df[['input', 'output', 'error_span', 'error_type']].to_json(
                    json_path, orient="records", indent=2
                )
            logger.debug(f"Saved {json_path}")

    save_split(train_df, "train")
    save_split(val_df, "val")
    save_split(test_df, "test")

    logger.info(f"✓ Saved datasets in {config['output'].get('formats', ['jsonl', 'csv', 'json'])} formats")


def generate_statistics(df: pd.DataFrame, filter_stats: Dict, output_dir: str):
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
        "filtering_stats": dict(filter_stats),
        "error_complexity": {
            "single_error": int(len(df[df['num_errors'] == 1])),
            "multiple_errors": int(len(df[df['num_errors'] > 1])),
            "max_errors_in_sentence": int(df['num_errors'].max()),
        }
    }

    # Save statistics
    stats_path = os.path.join(output_dir, "dataset_statistics.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("DATASET STATISTICS")
    logger.info("=" * 60)
    logger.info(f"Total examples: {stats['dataset_info']['total_examples']:,}")
    logger.info(f"Avg input length: {stats['dataset_info']['avg_input_length']:.1f} words")
    logger.info(f"Avg errors per example: {stats['dataset_info']['avg_errors_per_example']:.2f}")

    logger.info("\nError Type Distribution:")
    for error_type, count in sorted(error_dist.items(), key=lambda x: x[1], reverse=True):
        pct = stats['error_percentages'][error_type]
        logger.info(f"  {error_type:30s}: {count:6,} ({pct:5.1f}%)")

    logger.info("\nFiltering Statistics:")
    for key, value in filter_stats.items():
        logger.info(f"  {key:35s}: {value:6,}")


def save_error_analysis(df: pd.DataFrame, output_dir: str):
    """Save detailed error analysis and samples"""
    logger = logging.getLogger(__name__)

    # Sample examples per error type
    samples = {}
    for error_type in df['error_type'].unique():
        error_samples = df[df['error_type'] == error_type].head(50)
        samples[error_type] = [
            {
                "input": row["input"],
                "output": row["output"],
                "error_span": row["error_span"],
            }
            for _, row in error_samples.iterrows()
        ]

    samples_path = os.path.join(output_dir, "error_type_samples.json")
    with open(samples_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)

    # Save random examples for manual review
    review_samples = df.sample(n=min(100, len(df)), random_state=42)
    review_path = os.path.join(output_dir, "manual_review_samples.json")
    review_samples[['input', 'output', 'error_span', 'error_type']].to_json(
        review_path, orient="records", indent=2
    )

    logger.info(f"✓ Saved error analysis and review samples")


def process_item(item: Dict, error_detector: ImprovedErrorDetector,
                 quality_filter: DataQualityFilter, config: Dict[str, Any]) -> Optional[Dict]:
    """Process a single data item"""
    try:
        src = item['input'].replace('grammar: ', '').strip()
        tgt = item['target'].strip()

        # Quality checks
        if not quality_filter.is_valid_sentence(src):
            return None

        if not quality_filter.is_meaningful_correction(src, tgt):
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


def main():
    # Hardcoded paths - modify these as needed
    INPUT_PATH = "../processed_best/train.jsonl"  # Input file path
    OUTPUT_DIR = "../processed_best/cleaned"  # Output directory
    CONFIG_PATH = "../Data_Preprocess/config.yaml"  # Config file path
    LOG_DIR = "logs"  # Log directory

    # Processing parameters
    MAX_SAMPLES = None  # Set to None for all samples, or specify a number
    STREAMING_MODE = False  # Set to True for very large files

    # Load configuration
    config = load_config(CONFIG_PATH)

    # Setup logging
    logger = setup_logging(LOG_DIR)
    logger.info(f"Starting GEC dataset processing")
    logger.info(f"Input: {INPUT_PATH}")
    logger.info(f"Output: {OUTPUT_DIR}")
    logger.info(f"Config: {CONFIG_PATH}")
    logger.info(f"Max samples: {MAX_SAMPLES}")
    logger.info(f"Streaming mode: {STREAMING_MODE}")

    # Ensure output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Initialize components
    error_detector = ImprovedErrorDetector(config)
    quality_filter = DataQualityFilter(config)
    parallel_processor = ParallelProcessor(config)

    # Update config with parameters
    if MAX_SAMPLES:
        config['processing']['max_samples'] = MAX_SAMPLES

    # Process data based on mode
    if STREAMING_MODE:
        logger.info("Using streaming processing mode")

        # Define processing function for streaming
        def process_stream_item(item):
            return process_item(item, error_detector, quality_filter, config)

        # Create temporary output file
        temp_output = os.path.join(OUTPUT_DIR, "processed_temp.jsonl")
        processed_count, skipped_count = parallel_processor.stream_process_data(
            INPUT_PATH, temp_output, process_stream_item
        )

        logger.info(f"Stream processing complete: {processed_count} processed, {skipped_count} skipped")

        # Load processed data
        annotated_data = load_raw_data(temp_output, None, streaming=False)

        # Clean up temp file
        os.remove(temp_output)

    else:
        # Load data in memory
        raw_data = load_raw_data(
            INPUT_PATH,
            config['processing'].get('max_samples'),
            streaming=False
        )

        logger.info(f"Processing {len(raw_data)} examples in parallel")

        # Define processing function
        def process_batch_item(item):
            return process_item(item, error_detector, quality_filter, config)

        # Process in parallel
        annotated_data = parallel_processor.batch_process_data(
            raw_data,
            process_batch_item,
            batch_size=config['processing'].get('batch_size', 1000)
        )

    logger.info(f"✓ Successfully annotated {len(annotated_data)} examples")

    # Remove duplicates
    logger.info("Removing duplicates...")
    annotated_data = quality_filter.remove_duplicates(annotated_data)
    logger.info(f"After deduplication: {len(annotated_data)} examples")

    # Convert to DataFrame
    df = pd.DataFrame(annotated_data)

    # Balance dataset by error type
    logger.info("Balancing dataset...")
    balanced_df = balance_error_types(
        df,
        min_samples=config['balancing'].get('min_samples_per_type', 500),
        max_samples=config['balancing'].get('max_samples_per_type', 10000),
        enable_augmentation=config['balancing'].get('enable_augmentation', False)
    )

    # Split train/val/test
    train_size = int(len(balanced_df) * 0.90)
    val_size = int(len(balanced_df) * 0.05)

    train_df = balanced_df.iloc[:train_size]
    val_df = balanced_df.iloc[train_size:train_size + val_size]
    test_df = balanced_df.iloc[train_size + val_size:]

    logger.info(f"\nDataset splits:")
    logger.info(f"  Train: {len(train_df)}")
    logger.info(f"  Val:   {len(val_df)}")
    logger.info(f"  Test:  {len(test_df)}")

    # Save datasets
    save_datasets(train_df, val_df, test_df, OUTPUT_DIR, config)

    # Generate comprehensive statistics
    # Create filter stats dictionary
    filter_stats = {
        'filtered_invalid_sentence': 0,  # These would need to be tracked
        'filtered_trivial_correction': 0,
        'filtered_no_errors_detected': 0,
        'filtered_classification_failed': 0,
        'successfully_annotated': len(annotated_data)
    }

    generate_statistics(balanced_df, filter_stats, OUTPUT_DIR)

    # Save error analysis if configured
    if config['output'].get('save_samples', True):
        save_error_analysis(balanced_df, OUTPUT_DIR)

    logger.info(f"\n✅ Processing complete! Files saved to: {OUTPUT_DIR}")

    # Save final configuration
    config_path = os.path.join(OUTPUT_DIR, "processing_config.yaml")
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)

    logger.info(f"Configuration saved to: {config_path}")


if __name__ == "__main__":
    # Install dependencies if needed
    try:
        import Levenshtein
    except ImportError:
        print("Installing python-Levenshtein...")
        import subprocess

        subprocess.check_call(["pip", "install", "python-Levenshtein"])
        import Levenshtein

    try:
        import yaml
    except ImportError:
        print("Installing PyYAML...")
        import subprocess

        subprocess.check_call(["pip", "install", "PyYAML"])
        import yaml

    main()