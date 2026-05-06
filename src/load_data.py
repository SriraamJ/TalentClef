import pandas as pd

DATASET_NAME = "sschellhammer/CT26_Task1_SourceRetrievalForScientificWebClaims"


def load_collection(use_dummy=False):
    """
    Load scientific paper collection.

    If use_dummy=True, load tiny local dummy data.
    Otherwise, load official Hugging Face collection.
    """
    if use_dummy:
        return pd.read_json("data/dummy_collection.json")

    from datasets import load_dataset

    collection = load_dataset(
        DATASET_NAME,
        name="collection",
        token=True
    )
    return pd.DataFrame(collection["collection"])


def load_queries(lang="en", use_dummy=False):
    """
    Load train, dev, and test query data.

    If use_dummy=True, load tiny local dummy data.
    Otherwise, load official Hugging Face data.
    """
    if use_dummy:
        dev_df = pd.read_json("data/dummy_dev.json")
        train_df = dev_df.copy()
        test_df = dev_df.drop(columns=["pubkey"]).copy()
        return train_df, dev_df, test_df

    from datasets import load_dataset

    data = load_dataset(
        DATASET_NAME,
        name=lang,
        token=True
    )

    train_df = pd.DataFrame(data["train"])
    dev_df = pd.DataFrame(data["dev"])

    test_data = load_dataset(
        DATASET_NAME,
        name="test",
        token=True
    )
    test_df = pd.DataFrame(test_data[lang])

    return train_df, dev_df, test_df


if __name__ == "__main__":
    # Dummy mode for testing while Hugging Face access is pending.
    collection_df = load_collection(use_dummy=True)
    train_df, dev_df, test_df = load_queries("en", use_dummy=True)

    print("Collection:", collection_df.shape)
    print("Train:", train_df.shape)
    print("Dev:", dev_df.shape)
    print("Test:", test_df.shape)

    print("\nCollection columns:")
    print(collection_df.columns.tolist())

    print("\nQuery columns:")
    print(train_df.columns.tolist())

    print("\nExample paper:")
    print(collection_df.head(1))

    print("\nExample query:")
    print(train_df.head(1))
