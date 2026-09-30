from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError
from poemai_utils.aws.dynamodb import DynamoDB
from poemai_utils.aws.dynamodb_emulator import DynamoDBEmulator

TABLE = "conditional_items"
KEY = DynamoDB.dict_to_item({"pk": "tenant#1", "sk": "job#1"})


@pytest.fixture
def db():
    return DynamoDBEmulator(
        None, allowed_reserved_keywords=["status", "version", "owner"]
    )


def _error_code(exc):
    return exc.value.response["Error"]["Code"]


@pytest.mark.parametrize("method", ["put_item", "update_item", "delete_item"])
def test_client_proxy_forwards_only_supplied_options(method):
    client = MagicMock()
    wrapper = DynamoDB(
        SimpleNamespace(REGION_NAME="eu-central-2"),
        dynamodb_client=client,
        dynamodb_resource=MagicMock(),
    )
    required = {"TableName": TABLE}
    if method == "put_item":
        required["Item"] = KEY
    else:
        required["Key"] = KEY
    if method == "update_item":
        required["UpdateExpression"] = "SET #status = :ready"
    getattr(wrapper, method)(**required)
    getattr(client, method).assert_called_once_with(**required)

    getattr(client, method).reset_mock()
    options = {
        "ConditionExpression": "#status = :old",
        "ExpressionAttributeNames": {"#status": "status"},
        "ExpressionAttributeValues": {
            ":old": {"S": "queued"},
            ":ready": {"S": "ready"},
        },
        "ReturnValues": "ALL_NEW" if method == "update_item" else "ALL_OLD",
    }
    expected = {**required, **options}
    assert getattr(wrapper, method)(**expected) is getattr(client, method).return_value
    getattr(client, method).assert_called_once_with(**expected)


def test_conditional_put_preserves_old_item_on_failure_and_returns_old(db):
    initial = {"pk": "tenant#1", "sk": "job#1", "status": "queued", "version": 1}
    item = DynamoDB.dict_to_item(initial)
    assert (
        db.put_item(TABLE, item, ConditionExpression="attribute_not_exists(pk)")[
            "ResponseMetadata"
        ]["HTTPStatusCode"]
        == 200
    )

    with pytest.raises(ClientError) as exc:
        db.put_item(
            TABLE,
            DynamoDB.dict_to_item({**initial, "status": "changed"}),
            ConditionExpression="attribute_not_exists(pk)",
        )
    assert _error_code(exc) == "ConditionalCheckFailedException"
    assert db.get_item_by_pk_sk(TABLE, "tenant#1", "job#1") == initial

    response = db.put_item(
        TABLE,
        DynamoDB.dict_to_item({**initial, "status": "ready"}),
        ConditionExpression="#version = :version AND #status = :queued",
        ExpressionAttributeNames={"#version": "version", "#status": "status"},
        ExpressionAttributeValues={":version": {"N": "1"}, ":queued": {"S": "queued"}},
        ReturnValues="ALL_OLD",
    )
    assert DynamoDB.item_to_dict(response["Attributes"]) == initial


def test_conditional_update_checks_owner_version_and_missing_fields(db):
    db.store_item(
        TABLE,
        {
            "pk": "tenant#1",
            "sk": "job#1",
            "owner": "worker-a",
            "version": 2,
            "status": "running",
            "lease": 10,
            "artifacts": {"one": "first"},
        },
    )
    names = {
        "#owner": "owner",
        "#version": "version",
        "#lease": "lease",
        "#status": "status",
        "#artifacts": "artifacts",
        "#two": "two",
    }
    values = {
        ":owner": {"S": "worker-a"},
        ":version": {"N": "2"},
        ":limit": {"N": "11"},
        ":one": {"N": "1"},
        ":ready": {"S": "ready"},
        ":second": {"S": "second"},
    }
    response = db.update_item(
        TABLE,
        KEY,
        "SET #version = #version + :one, #status = :ready, "
        "#artifacts.#two = :second REMOVE #lease",
        ConditionExpression=(
            "#owner = :owner AND #version = :version AND #lease < :limit "
            "AND attribute_not_exists(#missing)"
        ),
        ExpressionAttributeNames={**names, "#missing": "missing"},
        ExpressionAttributeValues=values,
        ReturnValues="ALL_NEW",
    )
    item = DynamoDB.item_to_dict(response["Attributes"])
    assert item["version"] == 3
    assert item["status"] == "ready"
    assert item["artifacts"] == {"one": "first", "two": "second"}
    assert "lease" not in item

    with pytest.raises(ClientError) as exc:
        db.update_item(
            TABLE,
            KEY,
            "SET #status = :ready",
            ConditionExpression="#version = :version AND #owner = :owner",
            ExpressionAttributeNames=names,
            ExpressionAttributeValues=values,
        )
    assert _error_code(exc) == "ConditionalCheckFailedException"
    assert db.get_item_by_pk_sk(TABLE, "tenant#1", "job#1") == item

    nested = db.update_item(
        TABLE,
        KEY,
        "SET #artifacts.#two = :second",
        ExpressionAttributeNames={"#artifacts": "artifacts", "#two": "two"},
        ExpressionAttributeValues={":second": {"S": "second"}},
        ReturnValues="UPDATED_NEW",
    )
    assert DynamoDB.item_to_dict(nested["Attributes"]) == {
        "artifacts": {"two": "second"}
    }


def test_increment_with_missing_counter_and_or_lease_predicate(db):
    db.store_item(TABLE, {"pk": "tenant#1", "sk": "job#1", "status": "queued"})
    response = db.update_item(
        TABLE,
        KEY,
        "SET #attempts = if_not_exists(#attempts, :zero) + :one",
        ConditionExpression=(
            "#status = :queued AND (attribute_not_exists(#lease) " "OR #lease <= :now)"
        ),
        ExpressionAttributeNames={
            "#attempts": "attempts",
            "#status": "status",
            "#lease": "lease",
        },
        ExpressionAttributeValues={
            ":zero": {"N": "0"},
            ":one": {"N": "1"},
            ":queued": {"S": "queued"},
            ":now": {"N": "10"},
        },
        ReturnValues="UPDATED_NEW",
    )
    assert DynamoDB.item_to_dict(response["Attributes"]) == {"attempts": 1}


def test_conditional_delete_returns_old_and_leaves_data_on_failure(db):
    item = {"pk": "tenant#1", "sk": "job#1", "owner": "worker-a"}
    db.store_item(TABLE, item)
    with pytest.raises(ClientError) as exc:
        db.delete_item(
            TABLE,
            KEY,
            ConditionExpression="#owner = :owner",
            ExpressionAttributeNames={"#owner": "owner"},
            ExpressionAttributeValues={":owner": {"S": "worker-b"}},
        )
    assert _error_code(exc) == "ConditionalCheckFailedException"
    assert db.get_item_by_pk_sk(TABLE, "tenant#1", "job#1") == item

    response = db.delete_item(
        TABLE,
        KEY,
        ConditionExpression="#owner = :owner",
        ExpressionAttributeNames={"#owner": "owner"},
        ExpressionAttributeValues={":owner": {"S": "worker-a"}},
        ReturnValues="ALL_OLD",
    )
    assert DynamoDB.item_to_dict(response["Attributes"]) == item
    assert db.get_item_by_pk_sk(TABLE, "tenant#1", "job#1") is None


def test_two_conditional_claims_have_one_winner(db):
    db.store_item(TABLE, {"pk": "tenant#1", "sk": "job#1", "status": "queued"})

    def claim(owner):
        try:
            db.update_item(
                TABLE,
                KEY,
                "SET #owner = :owner, #status = :running",
                ConditionExpression="#status = :queued AND attribute_not_exists(#owner)",
                ExpressionAttributeNames={"#owner": "owner", "#status": "status"},
                ExpressionAttributeValues={
                    ":owner": {"S": owner},
                    ":running": {"S": "running"},
                    ":queued": {"S": "queued"},
                },
            )
            return True
        except ClientError as exc:
            assert exc.response["Error"]["Code"] == "ConditionalCheckFailedException"
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(claim, ["worker-a", "worker-b"])) == 1


def test_bad_update_is_service_error_without_mutation(db):
    item = {"pk": "tenant#1", "sk": "job#1", "version": 1}
    db.store_item(TABLE, item)
    with pytest.raises(ClientError) as exc:
        db.update_item(
            TABLE,
            KEY,
            "SET #version = bad_function(:one)",
            ExpressionAttributeNames={"#version": "version"},
            ExpressionAttributeValues={":one": {"N": "1"}},
        )
    assert _error_code(exc) == "ValidationException"
    assert db.get_item_by_pk_sk(TABLE, "tenant#1", "job#1") == item

    with pytest.raises(ClientError) as exc:
        db.update_item(
            TABLE,
            KEY,
            "SET #missing = :one",
            ExpressionAttributeValues={":one": {"N": "1"}},
        )
    assert _error_code(exc) == "ValidationException"

    with pytest.raises(ClientError) as exc:
        db.update_item(
            TABLE,
            KEY,
            "SET pk = :other",
            ExpressionAttributeValues={":other": {"S": "tenant#2"}},
        )
    assert _error_code(exc) == "ValidationException"
    assert db.get_item_by_pk_sk(TABLE, "tenant#1", "job#1") == item


def test_updated_new_includes_explicitly_written_unchanged_value(db):
    db.store_item(TABLE, {"pk": "tenant#1", "sk": "job#1", "version": 1})
    response = db.update_item(
        TABLE,
        KEY,
        "SET #version = :one",
        ExpressionAttributeNames={"#version": "version"},
        ExpressionAttributeValues={":one": {"N": "1"}},
        ReturnValues="UPDATED_NEW",
    )
    assert DynamoDB.item_to_dict(response["Attributes"]) == {"version": 1}


def test_low_level_proxy_accepts_reserved_attribute_names():
    db = DynamoDBEmulator(None)
    item = {"pk": "tenant#1", "sk": "job#1", "owner": "worker-a"}
    db.put_item(TABLE, DynamoDB.dict_to_item(item))
    assert db.get_item_by_pk_sk(TABLE, "tenant#1", "job#1") == item
