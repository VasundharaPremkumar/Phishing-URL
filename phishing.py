import pandas as pd
import numpy as np
import re
from urllib.parse import urlparse, parse_qs 
from sklearn.model_selection import train_test_split
import xgboost as xgb
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
import unicodedata 
import sys

warnings.filterwarnings("ignore", category=UserWarning)

# ===========================================================
# 1) FEATURE EXTRACTION
# ===========================================================
def extract_features(url):
    """Extract basic ML features from a given URL."""
    url = str(url).strip()
    url_low = url.lower()
    specials = "@!#$%^&*()+?=,<>/\\|;:'\"[]{}%"

    return {
        "url_length": len(url),
        "dot_count": url.count('.'),
        "hyphen_count": url.count('-'),
        "digit_count": sum(c.isdigit() for c in url),
        "special_count": sum(c in specials for c in url),
        "has_https": 1 if url_low.startswith("https") else 0,
        "has_ip": 1 if re.search(r"\d+\.\d+\.\d+\.\d+", url) else 0,
        "has_at": 1 if "@" in url else 0,
        "has_encoded": 1 if "%" in url else 0,
        "keyword_present": 1 if any(w in url_low for w in 
            ["login","secure","verify","update","account","bank",
             "signin","reset","security","pay","paypal"]) else 0
    }


# ===========================================================
# 2) LOAD DATASETS
# ===========================================================
try:
    # Assuming the data files exist in the execution environment
    df = pd.read_csv("phishing_dataset_60k_full.csv")
    brand_df = pd.read_csv("brand_list.csv")

    features_df = pd.DataFrame([extract_features(u) for u in df["url"]])
    final_df = pd.concat([features_df, df["label"]], axis=1)

    X = final_df.drop("label", axis=1)
    Y = final_df["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.20, random_state=42
    )

    BRANDS = brand_df["brand"].str.lower().tolist()
    print("Datasets loaded successfully.")

except FileNotFoundError as e:
    print(f"ERROR: Missing file → {e}")
    sys.exit()


MODEL_FEATURES = X.columns.tolist()


# ===========================================================
# 3) TRAIN MODEL
# ===========================================================
print("\n--- Training XGBoost Model ---")
model = xgb.XGBClassifier(
    objective='binary:logistic',
    n_estimators=300,
    learning_rate=0.05,
    max_depth=7,
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)

model.fit(x_train, y_train)
y_pred = model.predict(x_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))


# ===========================================================
# 4) SAFE LISTS (UPDATED)
# ===========================================================
SAFE_CDNS = [
    "fbcdn", "gstatic", "googleusercontent", "cloudfront",
    "akamai", "akamaihd", "cdn", "cdn77"
]

KNOWN_SAFE_DOMAINS = [
    "google.com","google.co.in","google.co.uk","github.com",
    "microsoft.com","microsoftonline.com",
    "apple.com","facebook.com","whatsapp.com", # Added whatsapp.com
    "twitter.com","linkedin.com","netflix.com",
    "amazon.com","amazon.in",
    "razorpay.com","payu.in","hdfcbank.co", # Corrected to hdfcbank.co
    "bbc.co.uk","gov.uk","duke.edu", "university.edu" # Added generic university
]

KNOWN_SAFE_PATTERNS = [
    "/oauth", "/authorize",
    "/login.microsoftonline.com",
    "/saml", "/sso", "/cas/login",
    "razorpay.com", "_payment", "checkout/embedded",
    "/l.php?u=", "/url?q="
]

SKIP_SUBDOMAIN_PARTS = ["www","mail","blog","ftp","m","en","app","secure","my","sso","cdn","images"]


# ===========================================================
# 5) LEVENSHTEIN
# ===========================================================
def levenshtein(a, b):
    """Calculates the Levenshtein distance between two strings."""
    dp = [[0]*(len(b)+1) for _ in range(len(a)+1)]
    for i in range(len(a)+1):
        dp[i][0] = i
    for j in range(len(b)+1):
        dp[0][j] = j
    for i in range(1,len(a)+1):
        for j in range(1,len(b)+1):
            cost = 0 if a[i-1]==b[j-1] else 1
            dp[i][j] = min(
                dp[i-1][j]+1,
                dp[i][j-1]+1,
                dp[i-1][j-1]+cost
            )
    return dp[-1][-1]


# ===========================================================
# 6) FIXED DOMAIN EXTRACTOR
# ===========================================================
def get_second_level_domain(url):
    """Extracts the Second-Level Domain (SLD), handling Punycode and multi-part TLDs."""
    try:
        domain = urlparse(url).netloc.split(":")[0].lower()
        if not domain:
            return ""

        parts = domain.split(".")
        decoded_parts = []
        
        # Decode Punycode label by label
        for p in parts:
            if p.startswith("xn--"):
                try:
                    decoded_parts.append(p.encode("ascii").decode("idna"))
                except:
                    decoded_parts.append(p)
            else:
                decoded_parts.append(p)

        parts = decoded_parts

        # Handle multi-part TLDs (e.g., .co.uk, .ac.in, .edu.in)
        if len(parts) >= 3 and parts[-2] in ["co","ac","org","gov","edu"]:
            return parts[-3]

        if len(parts) >= 2:
            return parts[-2]

        return parts[0]

    except:
        return ""


# ===========================================================
# 7) BRAND CHECK
# ===========================================================
def looks_like_brand_enhanced(url):
    """Checks for typosquatting, homographs, and brand impersonation."""
    url_lower = url.lower()
    parsed = urlparse(url)
    domain = parsed.netloc.lower()

    # 1. Whitelist Checks (Highest priority)
    if any(p.lower() in url_lower for p in KNOWN_SAFE_PATTERNS):
        return False
    if any(domain.endswith(safe) for safe in KNOWN_SAFE_DOMAINS):
        return False
    if any(c in domain for c in SAFE_CDNS):
        return False

    # Extract SLD and clean
    sld = get_second_level_domain(url)
    sld_clean = unicodedata.normalize("NFC", sld)
    # 💡 Cleaning to remove non-alphanumeric chars used for tricks
    sld_clean = ''.join(c for c in sld_clean if c.isalnum())
    sld_clean = sld_clean.replace("0","o").lower()


    # 2. Subdomain typo detection
    parts = domain.split(".")
    for part in parts:
        # Clean the subdomain part, including removing common separators
        p = part.lower().replace("-","").replace("_","").replace("0","o")

        if p == sld_clean or p in SKIP_SUBDOMAIN_PARTS:
            continue

        for brand in BRANDS:
            if abs(len(p) - len(brand)) > 2:
                continue
            # Distance 1 is a strong indicator for subdomains
            if levenshtein(p, brand) <= 1:
                return True

    # 3. SLD typo detection
    for brand in BRANDS:
        if abs(len(sld_clean) - len(brand)) > 2:
            continue
        
        d = levenshtein(sld_clean, brand)
        
        # Distance 0 means it's an exact match for a known brand, so it's safe (if not already whitelisted).
        if d == 0:
            return False
            
        # Distance 1 means a very likely typo/impersonation.
        if d <= 1:
            return True

    return False


# ===========================================================
# 8) TWO-STAGE CHECK
# ===========================================================
def check_phishing_two_stage(url):
    """Performs the full two-stage ML + Rule check on a single URL."""
    # --- ML Stage
    feats = extract_features(url)
    df_new = pd.DataFrame([feats]).reindex(columns=MODEL_FEATURES, fill_value=0)

    pred_prob = model.predict_proba(df_new)[0][1]

    if pred_prob >= 0.70:
        return True # ML model says PHISHING
    
    # --- Rule stage
    return looks_like_brand_enhanced(url) # True if Phishing, False if Legitimate


# ===========================================================
# 9) INTERACTIVE CHECKER
# ===========================================================
print("\n\n--- READY: TWO-STAGE ML + RULE ENGINE ---")

while True:
    url = input("\nEnter URL to test (or 'exit'): ")

    if url.lower() == "exit":
        break

    if not url.startswith("http"):
        url = "http://" + url

    is_phishing = False
    embedded_target = None

    # 1. Check the primary URL
    if check_phishing_two_stage(url):
        is_phishing = True

    # 2. Check embedded parameters if the primary URL is not flagged
    if not is_phishing:
        try:
            params = parse_qs(urlparse(url).query)
            for key in ["q","url","link","redirect","target"]:
                if key in params and params[key]:
                    target = params[key][0]
                    if target.startswith("http"):
                        if check_phishing_two_stage(target):
                            is_phishing = True
                            embedded_target = target
                            break
        except Exception:
            pass # Ignore parsing errors

    # --- OUTPUT CONSOLIDATION ---
    if is_phishing:
        if embedded_target:
            print(f"Prediction: **❌ Phishing (Hidden malicious target detected)**")
            print(f" → Hidden target: {embedded_target}")
        else:
            print("Prediction: **❌ Phishing**")
    else:
        print("Prediction: **✔️ Legitimate**")