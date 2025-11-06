"""
Script to download and prepare Aksharantar dataset for training.

This version handles the schema inconsistencies in the Aksharantar dataset
by processing each language's zip file individually.
"""

import os
import json
import zipfile
import argparse
from pathlib import Path
import pandas as pd
from tqdm import tqdm
from huggingface_hub import hf_hub_download


# Language code mappings
LANGUAGE_CODES = {
    # Cluster 1: Indo-Aryan (Devanagari and related scripts)
    "asm": "Assamese",
    "ben": "Bengali", 
    "gom": "Konkani",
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
    "sin": "Sinhala",
    "tam": "Tamil",
    "tel": "Telugu",
    
    # Cluster 3: Perso-Arabic script
    "kas": "Kashmiri",
    "snd": "Sindhi",
    "urd": "Urdu",
}

# Aksharantar uses slightly different codes
AKSHARANTAR_CODES = {
    "asm": "asm",
    "ben": "ben",
    "gom": "kok",  # Konkani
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
    "sin": "snd",  # Note: this maps to Sindhi in Aksharantar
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
        # Download the zip file from Hugging Face
        print(f"Downloading {aksharantar_code}.zip from Hugging Face...")
        zip_path = hf_hub_download(
            repo_id="ai4bharat/Aksharantar",
            filename=f"{aksharantar_code}.zip",
            repo_type="dataset"
        )
        print(f"Downloaded to: {zip_path}")
        
        # Extract and process the zip file
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            # List files in zip
            file_list = zip_ref.namelist()
            print(f"Files in archive: {file_list}")
            
            # Process train and validation files
            for split in ["train", "valid"]:
                json_filename = f"{aksharantar_code}_{split}.json"
                
                if json_filename not in file_list:
                    print(f"Warning: {json_filename} not found in archive")
                    continue
                
                print(f"Processing {json_filename}...")
                
                # Read JSON data
                with zip_ref.open(json_filename) as f:
                    data = []
                    for line in f:
                        try:
                            item = json.loads(line.decode('utf-8'))
                            # Keep only essential columns
                            cleaned_item = {
                                "english word": item.get("english word", ""),
                                "native word": item.get("native word", "")
                            }
                            data.append(cleaned_item)
                        except json.JSONDecodeError:
                            continue
                
                print(f"Loaded {len(data)} samples from {json_filename}")
                
                # Apply sample limit if specified
                if max_samples and len(data) > max_samples:
                    print(f"Limiting to {max_samples} samples (from {len(data)})")
                    data = data[:max_samples]
                
                # Convert to DataFrame
                df = pd.DataFrame(data)
                
                # Validate data
                if df.empty or "english word" not in df.columns or "native word" not in df.columns:
                    print(f"Warning: Invalid data in {json_filename}")
                    continue
                
                # Remove empty entries
                df = df[(df["english word"].str.len() > 0) & (df["native word"].str.len() > 0)]
                
                # Save as parquet
                split_name = "train" if split == "train" else "validation"
                output_file = os.path.join(output_dir, f"{lang_code}_{split_name}.parquet")
                df.to_parquet(output_file, index=False)
                print(f"✓ Saved {len(df)} samples to {output_file}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error processing {lang_code}: {e}")
        print(f"\nTroubleshooting:")
        print(f"1. Check your internet connection")
        print(f"2. Visit: https://huggingface.co/datasets/ai4bharat/Aksharantar")
        print(f"3. Manually download {aksharantar_code}.zip if needed")
        return False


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
    else:
        print("✓ All languages processed successfully!")
    
    print(f"\nData saved to: {args.output_dir}/")
    print("\nYou can now train models with:")
    print(f"  python train.py --languages {','.join([l for l in languages if l not in failed_languages])}")


if __name__ == "__main__":
    main()

