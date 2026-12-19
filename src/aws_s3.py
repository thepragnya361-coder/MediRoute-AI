
import boto3
from botocore.exceptions import ClientError
from pathlib import Path

BUCKET_NAME = "mediroute-ai-doomverse-2026"
AWS_REGION = "eu-north-1"

s3 = boto3.client("s3", region_name=AWS_REGION)


def list_files():
    print("\nMEDIROUTE AI - AWS S3 STORAGE")
    print("=" * 40)

    try:
        response = s3.list_objects_v2(Bucket=BUCKET_NAME)

        for item in response.get("Contents", []):
            print("Stored:", item["Key"])

    except ClientError as error:
        print("AWS Error:", error)


def download_model():
    try:
        model_path = Path("models/aws_best_demand_model.pkl")
        model_path.parent.mkdir(parents=True, exist_ok=True)

        print("\nDownloading ML model from AWS S3...")

        s3.download_file(
            BUCKET_NAME,
            "best_demand_model.pkl",
            str(model_path)
        )

        print("Model downloaded successfully!")
        print("Saved at:", model_path.resolve())

        return True

    except ClientError as error:
        print("Model download failed:", error)
        return False


if __name__ == "__main__":
    list_files()
    download_model()
