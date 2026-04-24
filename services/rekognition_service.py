from typing import Any, Dict

import boto3
from botocore.exceptions import ClientError


def aws_client(service_name: str, region: str):
    return boto3.client(service_name, region_name=region)


def compare_faces(
    source_bytes: bytes,
    target_bytes: bytes,
    threshold: float,
    region: str,
) -> Dict[str, Any]:
    rekognition = aws_client("rekognition", region)
    return rekognition.compare_faces(
        SourceImage={"Bytes": source_bytes},
        TargetImage={"Bytes": target_bytes},
        SimilarityThreshold=threshold,
    )


def detect_faces_gender(image_bytes: bytes, region: str) -> Dict[str, Any]:
    rekognition = aws_client("rekognition", region)
    return rekognition.detect_faces(
        Image={"Bytes": image_bytes},
        Attributes=["ALL"],
    )


def ensure_collection(collection_id: str, region: str) -> Dict[str, Any]:
    rekognition = aws_client("rekognition", region)
    try:
        return rekognition.create_collection(CollectionId=collection_id)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") == "ResourceAlreadyExistsException":
            return {"StatusCode": 200, "CollectionArn": f"existing::{collection_id}"}
        raise


def list_collections(region: str, max_results: int = 100) -> Dict[str, Any]:
    rekognition = aws_client("rekognition", region)
    return rekognition.list_collections(MaxResults=max_results)


def index_face(
    collection_id: str,
    image_bytes: bytes,
    external_image_id: str,
    region: str,
) -> Dict[str, Any]:
    rekognition = aws_client("rekognition", region)
    return rekognition.index_faces(
        CollectionId=collection_id,
        Image={"Bytes": image_bytes},
        ExternalImageId=external_image_id,
        MaxFaces=1,
        QualityFilter="AUTO",
        DetectionAttributes=["ALL"],
    )


def search_faces_by_image(
    collection_id: str,
    image_bytes: bytes,
    threshold: float,
    max_faces: int,
    region: str,
) -> Dict[str, Any]:
    rekognition = aws_client("rekognition", region)
    return rekognition.search_faces_by_image(
        CollectionId=collection_id,
        Image={"Bytes": image_bytes},
        FaceMatchThreshold=threshold,
        MaxFaces=max_faces,
    )
