# DATASET

You can find dataset in [https://github.com/sadirahman/Code-review-sentiment-analysis](https://github.com/sadirahman/Code-review-sentiment-analysis)

You can find the paper here [https://arxiv.org/abs/2508.16053](https://arxiv.org/abs/2508.16053)

## Dataset Structure

Please put it like this:

```
data/
├── code_reviews/                    # Original source files by category
│   ├── Efficient.txt               # Well-structured, helpful feedback
│   ├── NotEfficient.txt            # Poorly constructed or unhelpful comments
│   ├── SomeHowEfficient.txt        # Moderately useful feedback
│   └── SystemGenerated.txt         # Automated tool messages
├── code_reviews.csv                # Combined dataset with labels
└── code_reviews_cleaned.csv        # Preprocessed dataset ready for training
```

The `code_reviews.csv` and `code_reviews_cleaned` will created automatically by run `train.py`

## File Descriptions

### Original Source Files (`data/code_reviews/`)
- **Efficient.txt**: Contains code review comments that are well-structured and provide helpful feedback
- **NotEfficient.txt**: Contains poorly constructed or unhelpful code review comments
- **SomeHowEfficient.txt**: Contains moderately useful feedback with mixed effectiveness
- **SystemGenerated.txt**: Contains automated tool messages and system-generated comments

### Processed Datasets
- **code_reviews.csv**: Raw combined dataset with text and label columns
- **code_reviews_cleaned.csv**: Cleaned dataset after preprocessing (removing URLs, emails, special characters, etc.)

## Data Format

Each text file contains one code review comment per line. When combined into CSV format:

```csv
text,label
"this solution works fine in our iPhone XR",efficient
"dynamically calculating the height of footer cell based on the text",efficient
"in iPhone XR Landscape mode the last footer text overlaps with cell",efficient
```

## Categories

1. **Efficient**: Well-structured, helpful feedback that improves code quality
2. **Not Efficient**: Poorly constructed or unhelpful comments
3. **Somehow Efficient**: Moderately useful feedback with limited effectiveness
4. **System Generated**: Automated tool messages and system notifications
