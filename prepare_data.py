"""
Script to download and prepare Aksharantar dataset for training.

This script downloads the specified language data from the Aksharantar dataset
and converts it to parquet format for efficient loading during training.
"""

import os
import argparse
from datasets import load_dataset
import pandas as pd
from tqdm import tqdm


# Language code mappings (Aksharantar uses 3-letter codes)
LANGUAGE_CODES = {
    # Cluster 1: Indo-Aryan (Devanagari and related scripts)
    "asm": "Assamese",
    "ben": "Bengali", 
    "gom": "Konkani",  # Note: Aksharantar uses 'kok' for Konkani
    "guj": "Gujarati",
    "hin": "Hindi",
    "mai": "Maithili",
    "mar": "Marathi",
    "nep": "Nepali",
    "pan": "Punjabi",
    
    # Cluster 2: Dravidian
    "kan": "Kannada",
    "mal": "Malayalam",
    "mni": "Manipuri",
    "ori": "Oriya",
    "san": "Sanskrit",
    "sin": "Sinhala",  # Note: Aksharantar uses 'snd' for Sindhi, not Sinhala
    "tam": "Tamil",
    "tel": "Telugu",
    
    # Cluster 3: Perso-Arabic script
    "kas": "Kashmiri",
    "snd": "Sindhi",
    "urd": "Urdu",
}

# Aksharantar dataset uses slightly different codes
AKSHARANTAR_CODES = {
    "asm": "asm",
    "ben": "ben",
    "gom": "kok",  # Konkani in Aksharantar
    "guj": "guj",
    "hin": "hin",
    "mai": "mai",
    "mar": "mar",
    "nep": "nep",
    "pan": "pan",
    "kan": "kan",
    "mal": "mal",
    "mni": "mni",
    "ori": "ori",
    "san": "san",
    "sin": "snd",  # Note: this is actually Sindhi in Aksharantar
    "tam": "tam",
    "tel": "tel",
    "kas": "kas",
    "snd": "snd",
    "urd": "urd",
}


def download_and_prepare_language(lang_code, output_dir="data", max_samples=None):
    """
    Download and prepare data for a single language.
    
    Args:
        lang_code: Language code (e.g., 'hin', 'ben')
        output_dir: Directory to save the parquet files
        max_samples: Maximum number of samples to keep (None = all)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Get Aksharantar code
    aksharantar_code = AKSHARANTAR_CODES.get(lang_code, lang_code)
    lang_name = LANGUAGE_CODES.get(lang_code, lang_code)
    
    print(f"\n{'='*60}")
    print(f"Processing {lang_name} ({lang_code} -> {aksharantar_code})")
    print(f"{'='*60}")
    
    try:
        # Load dataset from Hugging Face
        # The Aksharantar dataset has all languages in one repo
        # We need to load each language's files separately
        dataset_name = "ai4bharat/Aksharantar"
        
        print(f"Loading {aksharantar_code} from {dataset_name}...")
        
        # Load only the specific language files
        # The dataset structure has separate zip files per language
        data_files = {
            "train": f"zip://{aksharantar_code}_train.json::https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/main/{aksharantar_code}.zip",
            "validation": f"zip://{aksharantar_code}_valid.json::https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/main/{aksharantar_code}.zip"
        }
        
        try:
            # Load with specific data files to avoid schema conflicts
            ds = load_dataset("json", data_files=data_files)
            print(f"Successfully loaded {aksharantar_code} dataset")
        except Exception as e:
            print(f"Error loading with direct URLs: {e}")
            print("Trying alternative method...")
            
            # Alternative: Try loading from cache if already downloaded
            try:
                ds = load_dataset(dataset_name, data_files={
                    "train": f"{aksharantar_code}_train.json",
                    "validation": f"{aksharantar_code}_valid.json"
                })
            except Exception as e2:
                print(f"Alternative method also failed: {e2}")
                raise
        
        # Process train and validation splits
        for split in ["train", "validation"]:
            if split not in ds:
                print(f"Warning: {split} split not found for {lang_code}")
                continue
                
            data = ds[split]
            
            # Apply sample limit if specified
            if max_samples and len(data) > max_samples:
                print(f"Limiting {split} to {max_samples} samples (from {len(data)})")
                data = data.select(range(max_samples))
            
            # Convert to pandas DataFrame
            df = data.to_pandas()
            
            # Ensure required columns exist
            if "english word" not in df.columns or "native word" not in df.columns:
                print(f"Warning: Missing required columns in {lang_code} {split}")
                print(f"Available columns: {df.columns.tolist()}")
                continue
            
            # Keep only the essential columns to avoid schema issues
            essential_cols = ["english word", "native word"]
            if "unique_identifier" in df.columns:
                essential_cols.append("unique_identifier")
            
            df = df[essential_cols]
            
            # Save as parquet
            output_file = os.path.join(output_dir, f"{lang_code}_{split}.parquet")
            df.to_parquet(output_file, index=False)
            print(f"Saved {len(df)} samples to {output_file}")
            
    except Exception as e:
        print(f"Error processing {lang_code}: {e}")
        print(f"\nTroubleshooting: You may need to manually download the data.")
        print(f"Visit: https://huggingface.co/datasets/ai4bharat/Aksharantar")
        print(f"Download {aksharantar_code}.zip and extract to {output_dir}/")
        return False
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare Aksharantar dataset for training"
    )
    parser.add_argument(
        "--languages",
        type=str,
        default="hin",
        help="Comma-separated language codes (e.g., 'hin,ben,tam')"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data",
        help="Directory to save the parquet files"
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum samples per split (for testing)"
    )
    parser.add_argument(
        "--cluster",
        type=str,
        choices=["cluster1", "cluster2", "cluster3", "all"],
        help="Download predefined language cluster"
    )
    
    args = parser.parse_args()
    
    # Define language clusters
    clusters = {
        "cluster1": ["asm", "ben", "gom", "guj", "hin", "mai", "mar", "nep", "pan"],
        "cluster2": ["kan", "mal", "mni", "ori", "san", "sin", "tam", "tel"],
        "cluster3": ["kas", "snd", "urd"],
        "all": list(LANGUAGE_CODES.keys())
    }
    
    # Determine which languages to process
    if args.cluster:
        languages = clusters[args.cluster]
        print(f"Processing {args.cluster}: {', '.join(languages)}")
    else:
        languages = [lang.strip() for lang in args.languages.split(",")]
    
    print(f"\nLanguages to process: {', '.join(languages)}")
    print(f"Output directory: {args.output_dir}")
    
    # Process each language
    success_count = 0
    failed_languages = []
    
    for lang in languages:
        if lang not in LANGUAGE_CODES:
            print(f"Warning: Unknown language code '{lang}', skipping...")
            failed_languages.append(lang)
            continue
        
        success = download_and_prepare_language(
            lang, 
            args.output_dir,
            args.max_samples
        )
        
        if success:
            success_count += 1
        else:
            failed_languages.append(lang)
    
    # Summary
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"Successfully processed: {success_count}/{len(languages)} languages")
    
    if failed_languages:
        print(f"Failed languages: {', '.join(failed_languages)}")
        print("\nNote: The Aksharantar dataset may require manual download.")
        print("Visit: https://huggingface.co/datasets/ai4bharat/Aksharantar")
    else:
        print("All languages processed successfully!")
    
    print(f"\nData saved to: {args.output_dir}/")
    print("\nYou can now train models with:")
    print(f"  python train.py --languages {','.join(languages)}")


if __name__ == "__main__":
    main()

