import os
import numpy as np
from llm_client import get_embeddings, rerank_matches, LLMError

def cosine_similarity(v1: list[float], v2: list[float]) -> float:
    v1_arr = np.array(v1)
    v2_arr = np.array(v2)
    
    norm1 = np.linalg.norm(v1_arr)
    norm2 = np.linalg.norm(v2_arr)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
        
    return float(np.dot(v1_arr, v2_arr) / (norm1 * norm2))

def match_features_to_paragraphs(features_text: list[str], paragraphs: list[dict]) -> list[dict]:
    if not features_text or not paragraphs:
        return []
        
    # Prepare inputs
    features = [{"id": i+1, "text": f} for i, f in enumerate(features_text)]
    feature_texts = [f["text"] for f in features]
    paragraph_texts = [p["text"] for p in paragraphs]
    
    # Get embeddings
    try:
        feature_embeddings = get_embeddings(feature_texts, format_type="feature")
        paragraph_embeddings = get_embeddings(paragraph_texts, format_type="paragraph")
    except LLMError:
        raise # Propagate to handle in app.py
        
    # Calculate similarities
    match_threshold = float(os.getenv("MATCH_THRESHOLD", "0.55"))
    top_k = int(os.getenv("TOP_K_PER_FEATURE", "8"))
    
    candidates_dict = {}
    
    for f_idx, f_emb in enumerate(feature_embeddings):
        similarities = []
        for p_idx, p_emb in enumerate(paragraph_embeddings):
            sim = cosine_similarity(f_emb, p_emb)
            similarities.append((p_idx, sim))
            
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_matches = similarities[:top_k]
        
        for p_idx, sim in top_matches:
            if sim >= match_threshold:
                p_id = paragraphs[p_idx]["id"]
                if p_id not in candidates_dict:
                    candidates_dict[p_id] = {
                        "paragraph_id": p_id,
                        "text": paragraphs[p_idx]["text"],
                        "score": sim,
                        "matched_feature_ids": [features[f_idx]["id"]],
                        "matched_features_text": [features[f_idx]["text"]],
                        "match_strength": "strong" if sim > 0.8 else "medium",
                        "reason": "Matched via semantic embeddings"
                    }
                else:
                    candidates_dict[p_id]["matched_feature_ids"].append(features[f_idx]["id"])
                    candidates_dict[p_id]["matched_features_text"].append(features[f_idx]["text"])
                    candidates_dict[p_id]["score"] = max(candidates_dict[p_id]["score"], sim)
                    
    candidate_paragraphs = list(candidates_dict.values())
    
    if not candidate_paragraphs:
        return []
        
    # Reranking
    enable_rerank = os.getenv("ENABLE_LLM_RERANK", "true").lower() == "true"
    if enable_rerank:
        try:
            # We don't want to send huge texts, candidate_paragraphs is already filtered
            # Pass only required info to reranker
            rerank_candidates = [{"paragraph_id": p["paragraph_id"], "text": p["text"]} for p in candidate_paragraphs]
            rerank_result = rerank_matches(features, rerank_candidates)
            
            # Map reranker results back
            reranked_matches = []
            valid_f_ids = {f["id"] for f in features}
            for match in rerank_result.get("matches", []):
                p_id = match.get("paragraph_id")
                
                # Filter out match_strength="none" and validate paragraph_id
                strength = str(match.get("match_strength", "")).lower()
                if strength == "none" or p_id not in candidates_dict:
                    continue
                    
                score = match.get("score", 0)
                try:
                    score = float(score)
                    if not (0.0 <= score <= 1.0):
                        score = 0.0 # invalid score, will be filtered out below if < threshold
                except (ValueError, TypeError):
                    score = 0.0
                    
                if score >= match_threshold:
                    p_info = candidates_dict[p_id]
                    p_info["score"] = score
                    
                    if strength in ["strong", "medium", "weak"]:
                        p_info["match_strength"] = strength
                        
                    p_info["reason"] = str(match.get("reason", p_info["reason"]))
                    
                    # Validate matched_feature_ids
                    if "matched_feature_ids" in match and isinstance(match["matched_feature_ids"], list):
                        f_ids = [fid for fid in match["matched_feature_ids"] if fid in valid_f_ids]
                        if f_ids:
                            p_info["matched_feature_ids"] = f_ids
                            p_info["matched_features_text"] = [f["text"] for f in features if f["id"] in f_ids]
                        
                    reranked_matches.append(p_info)
            candidate_paragraphs = reranked_matches
        except Exception:
            # Fallback to embedding-only results if reranker fails
            pass
            
    # Sort by score descending
    candidate_paragraphs.sort(key=lambda x: x["score"], reverse=True)
    return candidate_paragraphs

def group_matches_by_feature(features_text: list[str], matches: list[dict]) -> list[dict]:
    features = [{"id": i+1, "text": f} for i, f in enumerate(features_text)]
    
    grouped = []
    for feature in features:
        feature_id = feature["id"]
        feature_matches = []
        seen_pids = set()
        
        for match in matches:
            if feature_id in match.get("matched_feature_ids", []):
                p_id = match.get("paragraph_id")
                if p_id not in seen_pids:
                    feature_matches.append(match)
                    seen_pids.add(p_id)
                    
        # Sort feature_matches by score descending
        feature_matches.sort(key=lambda x: x.get("score", 0), reverse=True)
        
        grouped.append({
            "feature_id": feature_id,
            "feature_text": feature["text"],
            "matches": feature_matches
        })
        
    return grouped
