"""Empty the dedicated DynamoDB integration table.

Preview: AWS_PROFILE=sso_profile python tests/integration/empty_dynamodb_real_db.py
Delete:  AWS_PROFILE=sso_profile python tests/integration/empty_dynamodb_real_db.py --apply
"""

import argparse
import sys

import boto3

TABLE_NAME = "poemai-integration-test"
REGION_NAME = "eu-central-2"


def table_keys(client):
    paginator = client.get_paginator("scan")
    for page in paginator.paginate(
        TableName=TABLE_NAME,
        ProjectionExpression="#pk, #sk",
        ExpressionAttributeNames={"#pk": "pk", "#sk": "sk"},
        ConsistentRead=True,
    ):
        for item in page["Items"]:
            yield {"pk": item["pk"]["S"], "sk": item["sk"]["S"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply", action="store_true", help="Delete every item in the test table"
    )
    args = parser.parse_args()

    session = boto3.Session(region_name=REGION_NAME)
    client = session.client("dynamodb")
    table = client.describe_table(TableName=TABLE_NAME)["Table"]
    key_schema = {item["KeyType"]: item["AttributeName"] for item in table["KeySchema"]}
    if table["TableStatus"] != "ACTIVE" or key_schema != {
        "HASH": "pk",
        "RANGE": "sk",
    }:
        raise RuntimeError(f"Unexpected status or key schema for {TABLE_NAME}")

    keys = list(table_keys(client))
    if not args.apply:
        print(f"Dry run: {len(keys)} items would be deleted from {TABLE_NAME}.")
        return 0

    dynamodb_table = session.resource("dynamodb").Table(TABLE_NAME)
    with dynamodb_table.batch_writer() as batch:
        for key in keys:
            batch.delete_item(Key=key)

    remaining = sum(1 for _ in table_keys(client))
    print(f"Deleted {len(keys)} items from {TABLE_NAME}; {remaining} remain.")
    return 0 if remaining == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
