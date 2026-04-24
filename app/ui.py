from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError

from services.bedrock_service import DEFAULT_BEDROCK_PROMPT, bedrock_validate_faces
from services.rekognition_service import (
    compare_faces,
    detect_faces_gender,
    ensure_collection,
    index_face,
    list_collections,
    search_faces_by_image,
)
from utils.decision import first_face_gender, rule_based_verdict, score_from_compare

MAX_UPLOAD_SIZE_BYTES = 5 * 1024 * 1024
MAX_BULK_INDEX_IMAGES = 100


def is_file_size_valid(uploaded_file) -> bool:
    return uploaded_file is not None and uploaded_file.size <= MAX_UPLOAD_SIZE_BYTES


def normalize_gender(value: str) -> str:
    if not value:
        return "UNKNOWN"
    normalized = value.strip().upper()
    if normalized in {"MALE", "FEMALE"}:
        return normalized
    return "UNKNOWN"


def extract_bedrock_gender(result: Dict[str, Any]) -> str:
    return normalize_gender(str(result.get("gender", "")))


def normalize_liveness_result(result: Dict[str, Any]) -> str:
    liveness = result.get("liveness_assessment", {})
    value = str(liveness.get("result", "")).strip().lower()
    if value in {"live", "spoof_suspected", "unknown"}:
        return value
    return "unknown"


def run_face_match_mode(
    region: str,
    threshold: float,
    enable_bedrock: bool,
    bedrock_model: str,
    bedrock_prompt: str,
    show_api_responses: bool,
):
    st.subheader("Face Match (1:1)")
    st.caption("Compare source image vs target image with optional Bedrock parallel validation.")

    upload_col1, upload_col2 = st.columns(2)
    with upload_col1:
        source_file = st.file_uploader("Upload Source Image", type=["jpg", "jpeg", "png"], key="source_image")
        if source_file is not None:
            st.image(source_file, caption="Source Image Preview", use_container_width=True)
    with upload_col2:
        target_file = st.file_uploader("Upload Target Image", type=["jpg", "jpeg", "png"], key="target_image")
        if target_file is not None:
            st.image(target_file, caption="Target Image Preview", use_container_width=True)

    if st.button("Run Face Match"):
        if not source_file or not target_file:
            st.warning("Please upload both source image and target image.")
            return

        if not is_file_size_valid(source_file):
            st.error("Source image exceeds 5MB limit.")
            return
        if not is_file_size_valid(target_file):
            st.error("Target image exceeds 5MB limit.")
            return

        source_bytes = source_file.read()
        target_bytes = target_file.read()

        try:
            futures: List[Tuple[str, Any]] = []
            with ThreadPoolExecutor(max_workers=3) as executor:
                futures.append(("compare", executor.submit(compare_faces, source_bytes, target_bytes, threshold, region)))
                futures.append(("source_gender", executor.submit(detect_faces_gender, source_bytes, region)))
                futures.append(("target_gender", executor.submit(detect_faces_gender, target_bytes, region)))
                if enable_bedrock:
                    futures.append(
                        (
                            "bedrock",
                            executor.submit(
                                bedrock_validate_faces,
                                source_bytes,
                                target_bytes,
                                bedrock_model,
                                region,
                                bedrock_prompt,
                            ),
                        )
                    )

                results: Dict[str, Dict[str, Any]] = {}
                for key, future in futures:
                    results[key] = future.result()
        except (ClientError, BotoCoreError) as exc:
            st.error(f"AWS call failed: {exc}")
            return

        similarity = score_from_compare(results["compare"])
        verdict = rule_based_verdict(similarity, threshold)
        decision = verdict.decision
        reasons = list(verdict.reasons)

        if enable_bedrock and "bedrock" in results:
            source_result = results["bedrock"].get("source_image_result", {})
            target_result = results["bedrock"].get("target_image_result", {})
            source_bedrock_gender = extract_bedrock_gender(source_result)
            target_bedrock_gender = extract_bedrock_gender(target_result)
            reasons.append(f"Bedrock source gender: {source_bedrock_gender}")
            reasons.append(f"Bedrock target gender: {target_bedrock_gender}")

            if source_bedrock_gender != target_bedrock_gender:
                decision = "FAIL"
                reasons.append("Bedrock gender mismatch between source and target")
            elif source_bedrock_gender == "UNKNOWN":
                decision = "FAIL"
                reasons.append("Bedrock gender is UNKNOWN, cannot satisfy gender-match rule")

            source_liveness_result = normalize_liveness_result(source_result)
            target_liveness_result = normalize_liveness_result(target_result)
            if source_liveness_result in {"spoof_suspected", "unknown"}:
                reasons.append(f"WARNING: Bedrock source liveness result is {source_liveness_result}")
            if target_liveness_result in {"spoof_suspected", "unknown"}:
                reasons.append(f"WARNING: Bedrock target liveness result is {target_liveness_result}")

        st.markdown("### Decision")
        decision_color = {"PASS": "green", "FAIL": "red", "REVIEW": "orange"}.get(decision, "black")
        st.markdown(
            f"**Decision:** <span style='color:{decision_color}; font-weight:700; font-size:1.2rem'>{decision}</span>",
            unsafe_allow_html=True,
        )
        for reason in reasons:
            st.write(f"- {reason}")

        st.markdown("### Core Signals")
        st.write(f"- Top similarity: **{similarity:.2f}%**")
        st.write(f"- Source image detected gender: **{first_face_gender(results['source_gender'])}**")
        st.write(f"- Target image detected gender: **{first_face_gender(results['target_gender'])}**")

        if show_api_responses:
            st.markdown("### CompareFaces API Response")
            st.json(results["compare"])
            st.markdown("### DetectFaces API Response - Source Image")
            st.json(results["source_gender"])
            st.markdown("### DetectFaces API Response - Target Image")
            st.json(results["target_gender"])

        if enable_bedrock:
            st.markdown("### Bedrock Parallel Validation")
            st.json(results["bedrock"])


def run_face_search_mode(region: str, collection_id: str, threshold: float, max_faces: int, show_api_response: bool):
    st.subheader("Face Search (1:N)")
    st.caption("Upload one probe image and search against selected collection.")

    st.markdown("#### Search face")
    search_file = st.file_uploader("Upload probe image (max 5MB)", type=["jpg", "jpeg", "png"], key="search_face")
    if search_file is not None:
        st.image(search_file, caption="Probe Image Preview", width=320)
    if st.button("Run Face Search"):
        if not search_file:
            st.warning("Please upload probe image.")
            return
        if not is_file_size_valid(search_file):
            st.error("Probe image exceeds 5MB limit.")
            return
        try:
            result = search_faces_by_image(collection_id, search_file.read(), threshold, int(max_faces), region)
        except (ClientError, BotoCoreError) as exc:
            st.error(f"Search failed: {exc}")
            return

        matches = result.get("FaceMatches", [])
        st.markdown("### Search Result")
        st.write(f"Matches found: **{len(matches)}**")
        if matches:
            top1 = matches[0]
            top1_external_id = top1.get("Face", {}).get("ExternalImageId", "unknown")
            top1_similarity = top1.get("Similarity", 0.0)
            st.write(f"Top1: **{top1_external_id}** ({top1_similarity:.2f}%)")
        if show_api_response:
            st.markdown("### SearchFacesByImage API Response")
            st.json(result)


def run_face_indexing_mode(region: str, collection_id: str, external_id_prefix: str):
    st.subheader("Face Indexing")
    st.caption("Create/choose a collection and bulk index up to 100 images.")

    if st.button("Create / Ensure Collection"):
        try:
            result = ensure_collection(collection_id, region)
            st.success(f"Collection ready. StatusCode={result.get('StatusCode')}")
        except (ClientError, BotoCoreError) as exc:
            st.error(f"Create collection failed: {exc}")
            return

    files = st.file_uploader(
        "Bulk upload images for indexing (max 100 files, max 5MB each)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="bulk_enroll_faces",
    )

    if st.button("Run Bulk Indexing"):
        if not files:
            st.warning("Please upload at least one image.")
            return
        if len(files) > MAX_BULK_INDEX_IMAGES:
            st.error(f"Maximum {MAX_BULK_INDEX_IMAGES} images allowed per batch.")
            return

        progress = st.progress(0)
        success_count = 0
        failed_count = 0
        skipped_count = 0
        batch_results: List[Dict[str, str]] = []

        for idx, file in enumerate(files):
            if not is_file_size_valid(file):
                skipped_count += 1
                batch_results.append(
                    {
                        "file": file.name,
                        "status": "SKIPPED",
                        "detail": "File exceeds 5MB limit",
                    }
                )
                progress.progress((idx + 1) / len(files))
                continue

            external_image_id = f"{external_id_prefix}{Path(file.name).stem}"
            try:
                response = index_face(collection_id, file.read(), external_image_id, region)
                records = response.get("FaceRecords", [])
                if records:
                    success_count += 1
                    batch_results.append(
                        {
                            "file": file.name,
                            "status": "SUCCESS",
                            "detail": f"ExternalImageId={external_image_id}",
                        }
                    )
                else:
                    failed_count += 1
                    batch_results.append(
                        {
                            "file": file.name,
                            "status": "FAILED",
                            "detail": "No face indexed (check image quality)",
                        }
                    )
            except (ClientError, BotoCoreError) as exc:
                failed_count += 1
                batch_results.append(
                    {
                        "file": file.name,
                        "status": "FAILED",
                        "detail": str(exc),
                    }
                )

            progress.progress((idx + 1) / len(files))

        st.markdown("### Bulk Indexing Summary")
        st.write(f"- Total files: **{len(files)}**")
        st.write(f"- Success: **{success_count}**")
        st.write(f"- Failed: **{failed_count}**")
        st.write(f"- Skipped: **{skipped_count}**")
        st.dataframe(batch_results, use_container_width=True)


def render_face_match_page():
    bedrock_model_options = {
        "qwen.qwen3-vl-235b-a22b": "Qwen VL",
    }
    bedrock_model_ids = list(bedrock_model_options.keys())

    with st.sidebar:
        st.header("Face Match Settings")
        threshold = st.slider("Similarity threshold", min_value=50.0, max_value=99.0, value=90.0, step=1.0)
        enable_bedrock = st.checkbox("Enable Bedrock parallel validation", value=False)
        bedrock_model = st.selectbox(
            "Bedrock model",
            options=bedrock_model_ids,
            index=0,
            format_func=lambda model_id: bedrock_model_options[model_id],
            disabled=not enable_bedrock,
        )
        bedrock_prompt = st.text_area("Bedrock Prompt", value=DEFAULT_BEDROCK_PROMPT, height=260)
        show_api_responses = st.toggle("Show API responses", value=False)
        st.markdown("---")
        region = st.text_input("AWS Region", value="ap-northeast-1")

    st.title("Cloud Kinetics - Facial Recognition POC")
    run_face_match_mode(
        region,
        threshold,
        enable_bedrock,
        bedrock_model,
        bedrock_prompt,
        show_api_responses,
    )


def render_face_search_page():
    collection_options: List[str] = []
    with st.sidebar:
        st.header("Face Search Settings")
        region = st.text_input("AWS Region", value="ap-northeast-1")
        st.button("Refresh Collections")
        try:
            collection_options = list_collections(region).get("CollectionIds", [])
        except (ClientError, BotoCoreError) as exc:
            st.warning(f"Unable to list collections: {exc}")

        if collection_options:
            collection_id = st.selectbox("Collection ID", options=collection_options)
        else:
            collection_id = st.text_input("Collection ID", value="cloud-kinetics-poc-collection")
        threshold = st.slider("Face match threshold", min_value=50.0, max_value=99.0, value=90.0, step=1.0)
        max_faces = st.number_input("Max results", min_value=1, max_value=20, value=10, step=1)
        show_api_response = st.toggle("Show API response", value=False)

    st.title("Face Search (1:N)")
    run_face_search_mode(region, collection_id, float(threshold), int(max_faces), show_api_response)


def render_face_indexing_page():
    with st.sidebar:
        st.header("Face Indexing Settings")
        region = st.text_input("AWS Region", value="ap-northeast-1")
        collection_id = st.text_input("Collection ID", value="cloud-kinetics-poc-collection")
        external_id_prefix = st.text_input("ExternalImageId Prefix", value="customer-")

    st.title("Face Indexing")
    run_face_indexing_mode(region, collection_id, external_id_prefix)
