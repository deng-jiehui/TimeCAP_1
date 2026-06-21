from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT_DIR / "data" / "raw" / "fnspid"
INTERIM_DIR = ROOT_DIR / "data" / "interim" / "fnspid_pilot"
PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "fnspid_pilot"
OUTPUT_DIR = ROOT_DIR / "outputs" / "fnspid_pilot"

TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "JPM", "XOM", "JNJ"]

COMPANY_ALIASES = {
    "AAPL": ["apple", "apple inc"],
    "MSFT": ["microsoft", "microsoft corp", "microsoft corporation"],
    "AMZN": ["amazon", "amazon.com", "amazon com"],
    "GOOGL": ["alphabet", "google", "alphabet inc"],
    "META": ["meta", "meta platforms", "facebook"],
    "NVDA": ["nvidia", "nvidia corp", "nvidia corporation"],
    "TSLA": ["tesla", "tesla inc"],
    "JPM": ["jpmorgan", "jpmorgan chase", "jp morgan", "jp morgan chase"],
    "XOM": ["exxon", "exxon mobil", "exxonmobil"],
    "JNJ": ["johnson & johnson", "johnson and johnson", "jnj"],
}

FNSPID_PRICE_URL = "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_price/full_history.zip"
FNSPID_NEWS_URL = "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/All_external.csv"
FNSPID_GITHUB_URL = "https://github.com/Zdong104/FNSPID_Financial_News_Dataset"
FNSPID_HF_URL = "https://huggingface.co/datasets/Zihan1004/FNSPID"

PRICE_ZIP = RAW_DIR / "full_history.zip"
NEWS_CSV = RAW_DIR / "All_external.csv"

PRICE_CLEAN_CSV = INTERIM_DIR / "prices_clean.csv"
NEWS_CLEAN_CSV = INTERIM_DIR / "news_clean.csv"

RAW_TEXT_JSONL = PROCESSED_DIR / "fnspid_pilot_rawtext.jsonl"
RETRIEVED_JSONL = PROCESSED_DIR / "fnspid_pilot_retrieved.jsonl"
STRUCTURED_STUB_JSONL = PROCESSED_DIR / "fnspid_pilot_structured_stub.jsonl"

LABEL_AUDIT_JSON = PROCESSED_DIR / "label_audit.json"
DATASET_AUDIT_JSON = PROCESSED_DIR / "dataset_audit.json"
AUDIT_SAMPLES_CSV = PROCESSED_DIR / "audit_samples.csv"

HISTORY_DAYS = 20
NEWS_LOOKBACK_DAYS = 7
MAX_RETRIEVED_NEWS = 10
MAX_RAW_NEWS = 50
FIXED_RETURN_THRESHOLD = 0.005
MIN_TRAIN_CLASS_FRACTION = 0.15

