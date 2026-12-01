import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from itertools import combinations
from io import BytesIO

st.set_page_config(page_title="Association Rule Mining", page_icon="🛒", layout="wide")

st.title("🛒 Association Rule Mining – Market Basket Analysis")
st.write("Find products that are frequently purchased together using the Apriori algorithm.")

# -------------------- SIDEBAR NAVIGATION --------------------
PAGES = [
    "Data Collection", "Data Cleaning", "EDA", "Basket Matrix",
    "Frequent Itemsets", "Association Rules", "Product Recommendations",
    "Download Results"
]
if "page" not in st.session_state:
    st.session_state.page = PAGES[0]

with st.sidebar:
    st.header("Navigation")
    for page_name in PAGES:
        if st.button(
            page_name,
            use_container_width=True,
            type="primary" if st.session_state.page == page_name else "secondary"
        ):
            st.session_state.page = page_name
    st.divider()
    st.caption("Market Basket Analysis")

# -------------------- DATA LOADING --------------------
DEFAULT_PATH = r"C:\Users\admin\Desktop\Tops Technology\Machine Learning\data set\0 Projects\0 Final Projects\Project 10 - Associative rule mining streamlit app\Groceries_dataset.csv"

@st.cache_data(show_spinner=False)
def read_csv_bytes(file_bytes):
    from io import BytesIO
    return pd.read_csv(BytesIO(file_bytes))

@st.cache_data(show_spinner=False)
def read_csv_path(file_path):
    return pd.read_csv(file_path)

@st.cache_data(show_spinner=False)
def clean_dataset(raw):
    data = raw.copy()
    data.columns = data.columns.astype(str).str.strip()
    required = ["Member_number", "Date", "itemDescription"]
    missing_columns = [col for col in required if col not in data.columns]
    if missing_columns:
        raise ValueError(
            "Required columns missing: " + ", ".join(missing_columns)
            + ". Expected columns: Member_number, Date, itemDescription."
        )

    original_rows = len(data)
    data = data[required].copy()
    data = data.dropna(subset=required)
    data["Member_number"] = data["Member_number"].astype(str).str.strip()
    data["Date"] = pd.to_datetime(data["Date"], dayfirst=True, errors="coerce")
    data["itemDescription"] = (
        data["itemDescription"].astype(str).str.strip().str.lower()
    )
    data = data.dropna(subset=["Date"])
    data = data[data["itemDescription"].ne("")]
    data = data.drop_duplicates(
        subset=["Member_number", "Date", "itemDescription"]
    )
    data["Transaction"] = (
        data["Member_number"] + "_" + data["Date"].dt.strftime("%Y-%m-%d")
    )
    removed_rows = original_rows - len(data)
    return data, removed_rows

@st.cache_data(show_spinner=False)
def create_basket(cleaned):
    basket = pd.crosstab(cleaned["Transaction"], cleaned["itemDescription"])
    return basket.gt(0)

# -------------------- DATA LOADING --------------------
DEFAULT_PATH = r"C:\Users\admin\Desktop\Tops Technology\Machine Learning\data set\0 Projects\0 Final Projects\Project 10 - Associative rule mining streamlit app\Groceries_dataset.csv"

@st.cache_data(show_spinner=False)
def read_csv_path(file_path):
    return pd.read_csv(file_path)

@st.cache_data(show_spinner=False)
def clean_dataset(raw):
    data = raw.copy()
    data.columns = data.columns.astype(str).str.strip()
    required = ["Member_number", "Date", "itemDescription"]
    missing_columns = [col for col in required if col not in data.columns]
    if missing_columns:
        raise ValueError(
            "Required columns missing: " + ", ".join(missing_columns)
            + ". Expected columns: Member_number, Date, itemDescription."
        )

    original_rows = len(data)
    data = data[required].copy()
    data = data.dropna(subset=required)
    data["Member_number"] = data["Member_number"].astype(str).str.strip()
    data["Date"] = pd.to_datetime(data["Date"], dayfirst=True, errors="coerce")
    data["itemDescription"] = (
        data["itemDescription"].astype(str).str.strip().str.lower()
    )
    data = data.dropna(subset=["Date"])
    data = data[data["itemDescription"].ne("")]
    data = data.drop_duplicates(
        subset=["Member_number", "Date", "itemDescription"]
    )
    data["Transaction"] = (
        data["Member_number"] + "_" + data["Date"].dt.strftime("%Y-%m-%d")
    )
    removed_rows = original_rows - len(data)
    return data, removed_rows

@st.cache_data(show_spinner=False)
def create_basket(cleaned):
    basket = pd.crosstab(cleaned["Transaction"], cleaned["itemDescription"])
    return basket.gt(0)

try:
    raw_data = read_csv_path(DEFAULT_PATH)
    dataset_source = DEFAULT_PATH
    cleaned_data, removed_rows = clean_dataset(raw_data)
    basket = create_basket(cleaned_data)
except FileNotFoundError:
    st.error("Groceries_dataset.csv was not found at the configured path. Check that the CSV is saved in your Project 10 folder.")
    st.code(DEFAULT_PATH, language="text")
    st.stop()
except Exception as error:
    st.error(f"Dataset could not be loaded: {error}")
    st.stop()

st.caption("Dataset loaded automatically from your Groceries_dataset.csv file.")

# -------------------- APRIORI IMPLEMENTATION --------------------
def run_apriori(basket_df, min_support, max_length):
    """
    Apriori using vertical transaction-ID sets.
    This implementation does not require mlxtend.
    """
    transactions = [
        set(row.index[row.values])
        for _, row in basket_df.iterrows()
    ]
    transaction_count = len(transactions)
    if transaction_count == 0:
        return pd.DataFrame(columns=["itemsets", "support"])

    item_tidsets = {}
    for item in basket_df.columns:
        tids = frozenset(
            index for index, transaction in enumerate(transactions)
            if item in transaction
        )
        if len(tids) / transaction_count >= min_support:
            item_tidsets[frozenset([item])] = tids

    frequent = dict(item_tidsets)
    all_frequent = dict(item_tidsets)
    current_level = dict(item_tidsets)
    k = 2

    while current_level and k <= max_length:
        previous_itemsets = list(current_level.keys())
        candidates = set()

        for i in range(len(previous_itemsets)):
            for j in range(i + 1, len(previous_itemsets)):
                candidate = previous_itemsets[i] | previous_itemsets[j]
                if len(candidate) != k:
                    continue
                # Apriori property: every (k-1)-subset must be frequent.
                if all(
                    frozenset(subset) in current_level or
                    frozenset(subset) in all_frequent
                    for subset in combinations(candidate, k - 1)
                ):
                    candidates.add(candidate)

        next_level = {}
        for candidate in candidates:
            candidate_items = list(candidate)
            tids = None
            for item in candidate_items:
                singleton_tids = item_tidsets.get(frozenset([item]))
                if singleton_tids is None:
                    tids = frozenset()
                    break
                tids = singleton_tids if tids is None else tids.intersection(singleton_tids)
                if not tids:
                    break

            # Intersecting singleton TID sets gives the exact support.
            if tids is not None and len(tids) / transaction_count >= min_support:
                next_level[candidate] = tids

        current_level = next_level
        all_frequent.update(current_level)
        k += 1

    rows = []
    for itemset, tids in all_frequent.items():
        rows.append({
            "itemsets": itemset,
            "support": len(tids) / transaction_count
        })

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(
            ["support"], ascending=False
        ).reset_index(drop=True)
    return result

def generate_rules(itemsets_df, min_confidence, min_lift):
    support_map = {
        frozenset(row["itemsets"]): float(row["support"])
        for _, row in itemsets_df.iterrows()
    }
    rules = []
    for itemset, itemset_support in support_map.items():
        if len(itemset) < 2:
            continue
        items = list(itemset)
        for antecedent_size in range(1, len(items)):
            for antecedent_tuple in combinations(items, antecedent_size):
                antecedent = frozenset(antecedent_tuple)
                consequent = itemset - antecedent
                antecedent_support = support_map.get(antecedent)
                consequent_support = support_map.get(consequent)
                if not antecedent_support or not consequent_support:
                    continue
                confidence = itemset_support / antecedent_support
                lift = confidence / consequent_support
                if confidence >= min_confidence and lift >= min_lift:
                    rules.append({
                        "antecedents": antecedent,
                        "consequents": consequent,
                        "support": itemset_support,
                        "confidence": confidence,
                        "lift": lift
                    })
    if not rules:
        return pd.DataFrame(
            columns=["antecedents", "consequents", "support", "confidence", "lift"]
        )
    return pd.DataFrame(rules).sort_values(
        ["lift", "confidence", "support"], ascending=False
    ).reset_index(drop=True)

def itemset_text(itemset):
    return ", ".join(sorted(str(item) for item in itemset))

# -------------------- PAGE CONTENT --------------------
page = st.session_state.page

if page == "Data Collection":
    st.header("1. Data Collection")
    st.write(
        "This dataset contains grocery purchase records. Each row represents "
        "one product bought by a member on a particular date. We create a "
        "transaction using Member_number + Date."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(raw_data):,}")
    c2.metric("Columns", len(raw_data.columns))
    c3.metric("Unique Members", f"{raw_data['Member_number'].nunique():,}")
    c4.metric("Unique Products", f"{raw_data['itemDescription'].nunique():,}")
    st.subheader("Dataset Preview")
    st.dataframe(raw_data.head(20), use_container_width=True)
    st.subheader("Dataset Information")
    info = pd.DataFrame({
        "Column": raw_data.columns,
        "Data Type": [str(dtype) for dtype in raw_data.dtypes],
        "Missing Values": [int(value) for value in raw_data.isna().sum()]
    })
    st.dataframe(info, use_container_width=True, hide_index=True)
    st.caption(f"Data source: {dataset_source}")

elif page == "Data Cleaning":
    st.header("2. Data Cleaning")
    st.write(
        "Cleaning steps: remove missing values, parse dates, standardize product "
        "names, remove blank product names and remove duplicate member-date-product rows."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Original Rows", f"{len(raw_data):,}")
    c2.metric("Removed Rows", f"{removed_rows:,}")
    c3.metric("Cleaned Rows", f"{len(cleaned_data):,}")
    st.subheader("Cleaned Dataset Preview")
    st.dataframe(cleaned_data.head(20), use_container_width=True)
    st.subheader("Missing Values After Cleaning")
    st.dataframe(
        cleaned_data.isna().sum().rename("Missing Values").to_frame(),
        use_container_width=True
    )
    st.download_button(
        "Download Cleaned Dataset",
        cleaned_data.to_csv(index=False).encode("utf-8"),
        "cleaned_groceries_dataset.csv",
        "text/csv"
    )

elif page == "EDA":
    st.header("3. Exploratory Data Analysis")
    c1, c2, c3 = st.columns(3)
    c1.metric("Transactions", f"{basket.shape[0]:,}")
    c2.metric("Unique Products", f"{basket.shape[1]:,}")
    c3.metric("Average Items / Basket", f"{basket.sum(axis=1).mean():.2f}")

    st.subheader("Top 20 Most Purchased Products")
    top_products = (
        cleaned_data["itemDescription"].value_counts().head(20)
        .rename_axis("Product").reset_index(name="Purchase Count")
    )
    st.plotly_chart(
        px.bar(
            top_products.sort_values("Purchase Count"),
            x="Purchase Count", y="Product", orientation="h",
            title="Top 20 Purchased Products"
        ),
        use_container_width=True
    )

    st.subheader("Number of Items per Transaction")
    basket_sizes = basket.sum(axis=1).rename("Items per Transaction").reset_index()
    st.plotly_chart(
        px.histogram(
            basket_sizes, x="Items per Transaction", nbins=20,
            title="Distribution of Basket Size"
        ),
        use_container_width=True
    )

    st.subheader("Monthly Transaction Count")
    monthly = (
        cleaned_data.groupby(cleaned_data["Date"].dt.to_period("M"))
        ["Transaction"].nunique().reset_index(name="Transactions")
    )
    monthly["Month"] = monthly["Date"].astype(str)
    st.plotly_chart(
        px.line(monthly, x="Month", y="Transactions", title="Transactions Over Time"),
        use_container_width=True
    )
    st.dataframe(top_products, use_container_width=True, hide_index=True)

elif page == "Basket Matrix":
    st.header("4. Transaction / Basket Matrix")
    st.write(
        "Rows represent transactions and columns represent products. "
        "1 means the product is present in that transaction; 0 means it is absent."
    )
    st.metric("Basket Matrix Shape", f"{basket.shape[0]:,} × {basket.shape[1]:,}")
    st.dataframe(basket.iloc[:20, :20].astype(int), use_container_width=True)
    st.download_button(
        "Download Basket Matrix",
        basket.astype(int).to_csv().encode("utf-8"),
        "grocery_basket_matrix.csv",
        "text/csv"
    )

elif page == "Frequent Itemsets":
    st.header("5. Frequent Itemset Mining – Apriori")
    st.write(
        "Apriori finds product combinations that occur in at least the selected "
        "proportion of all transactions. For this grocery dataset, start around 0.005 support. This version is implemented directly "
        "in Python and does not require the mlxtend package."
    )
    c1, c2 = st.columns(2)
    with c1:
        min_support = st.slider(
            "Minimum Support", min_value=0.001, max_value=0.20,
            value=0.005, step=0.001, format="%.3f"
        )
    with c2:
        max_length = st.slider("Maximum Itemset Length", 1, 4, 3)

    if st.button("Run Apriori Algorithm", type="primary"):
        with st.spinner("Finding frequent itemsets. This may take a little time..."):
            found_itemsets = run_apriori(basket, min_support, max_length)
        st.session_state.frequent_itemsets = found_itemsets
        st.session_state.min_support = min_support
        st.session_state.max_length = max_length
        st.session_state.rules = None

    if st.session_state.get("frequent_itemsets") is not None:
        itemsets_df = st.session_state.frequent_itemsets.copy()
        st.success(f"Found {len(itemsets_df):,} frequent itemsets.")
        if itemsets_df.empty:
            st.warning("No itemsets found. Try reducing Minimum Support.")
        else:
            display = itemsets_df.copy()
            display["Itemset"] = display["itemsets"].apply(itemset_text)
            display["Number of Items"] = display["itemsets"].apply(len)
            st.dataframe(
                display[["Itemset", "Number of Items", "support"]],
                use_container_width=True,
                hide_index=True
            )
            top_sets = display.head(20).copy()
            st.plotly_chart(
                px.bar(
                    top_sets.sort_values("support"),
                    x="support", y="Itemset", orientation="h",
                    title="Top Frequent Itemsets by Support"
                ),
                use_container_width=True
            )
            csv_itemsets = display.drop(columns="itemsets").to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Frequent Itemsets",
                csv_itemsets,
                "frequent_itemsets.csv",
                "text/csv"
            )

elif page == "Association Rules":
    st.header("6. Association Rule Generation")
    st.write(
        "A rule has the form Antecedent → Consequent. Support measures how often "
        "the combination occurs, confidence measures the conditional probability, "
        "and lift compares the rule with independent purchase."
    )
    itemsets_df = st.session_state.get("frequent_itemsets")
    if itemsets_df is None or itemsets_df.empty:
        st.info("First open Frequent Itemsets and run the Apriori algorithm.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            min_confidence = st.slider(
                "Minimum Confidence", 0.01, 1.0, 0.05, 0.01
            )
        with c2:
            min_lift = st.number_input(
                "Minimum Lift", min_value=0.0, value=1.0, step=0.1
            )
        # Recalculate automatically whenever the confidence or lift control changes.
        with st.spinner("Generating association rules..."):
            rules_df = generate_rules(itemsets_df, min_confidence, min_lift)
        st.session_state.rules = rules_df
        if rules_df is not None:
            st.metric("Rules Generated", f"{len(rules_df):,}")
            if rules_df.empty:
                st.warning("No rules matched. Reduce confidence or lift threshold.")
            else:
                show_rules = rules_df.copy()
                show_rules["Rule"] = show_rules.apply(
                    lambda row: itemset_text(row["antecedents"])
                    + "  →  " + itemset_text(row["consequents"]),
                    axis=1
                )
                st.dataframe(
                    show_rules[["Rule", "support", "confidence", "lift"]].head(100),
                    use_container_width=True,
                    hide_index=True
                )
                st.plotly_chart(
                    px.scatter(
                        show_rules, x="support", y="confidence",
                        color="lift", hover_name="Rule",
                        title="Association Rules: Support vs Confidence"
                    ),
                    use_container_width=True
                )
                csv_rules = show_rules.drop(
                    columns=["antecedents", "consequents"]
                ).to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Association Rules",
                    csv_rules,
                    "association_rules.csv",
                    "text/csv"
                )

elif page == "Product Recommendations":
    st.header("7. Product Recommendations")
    st.write(
        "Select a product. The app uses association rules to suggest products "
        "that were commonly purchased with it."
    )
    rules_df = st.session_state.get("rules")
    if rules_df is None or rules_df.empty:
        st.info("Generate Association Rules first.")
    else:
        all_products = sorted(basket.columns.tolist())
        selected_product = st.selectbox("Select a product", all_products)
        matching = rules_df[
            rules_df["antecedents"].apply(lambda items: selected_product in items)
        ].copy()
        if matching.empty:
            st.warning(
                "No recommendations found for this product with the current rule thresholds. "
                "Try lowering Minimum Confidence or Minimum Lift."
            )
        else:
            matching["Recommended Products"] = matching["consequents"].apply(itemset_text)
            matching = matching.sort_values(
                ["lift", "confidence"], ascending=False
            )
            st.subheader(f"Products associated with: {selected_product}")
            st.dataframe(
                matching[["Recommended Products", "support", "confidence", "lift"]].head(20),
                use_container_width=True,
                hide_index=True
            )

elif page == "Download Results":
    st.header("8. Download Results")
    st.write("Download the cleaned dataset, basket matrix, frequent itemsets and generated rules.")
    st.download_button(
        "Download Cleaned Dataset",
        cleaned_data.to_csv(index=False).encode("utf-8"),
        "cleaned_groceries_dataset.csv",
        "text/csv"
    )
    st.download_button(
        "Download Basket Matrix",
        basket.astype(int).to_csv().encode("utf-8"),
        "grocery_basket_matrix.csv",
        "text/csv"
    )
    itemsets_df = st.session_state.get("frequent_itemsets")
    if itemsets_df is not None and not itemsets_df.empty:
        export_itemsets = itemsets_df.copy()
        export_itemsets["itemsets"] = export_itemsets["itemsets"].apply(itemset_text)
        st.download_button(
            "Download Frequent Itemsets",
            export_itemsets.to_csv(index=False).encode("utf-8"),
            "frequent_itemsets.csv",
            "text/csv"
        )
    rules_df = st.session_state.get("rules")
    if rules_df is not None and not rules_df.empty:
        export_rules = rules_df.copy()
        export_rules["antecedents"] = export_rules["antecedents"].apply(itemset_text)
        export_rules["consequents"] = export_rules["consequents"].apply(itemset_text)
        st.download_button(
            "Download Association Rules",
            export_rules.to_csv(index=False).encode("utf-8"),
            "association_rules.csv",
            "text/csv"
        )

st.divider()
st.caption(
    "Project: Association Rule Mining | Dataset: Groceries_dataset.csv | "
    "Apriori implementation uses Python, Pandas and NumPy (no mlxtend required)."
)
