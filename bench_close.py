import json
import os
import re
import sys
import time
import random
import importlib
import argparse
from pathlib import Path
import pandas as pd
from collections import deque
import hashlib

# Configuration
PROJECT_ROOT = Path(__file__).parent
QA_FILE = PROJECT_ROOT / "polished_QA.json"
SYSTEM_PROMPT_FILE = PROJECT_ROOT / "prompts" / "system prompt.txt"
RESULTS_DIR = PROJECT_ROOT / "results"

# Interaction Budget Configuration
# bb (redundancy factor) used for dynamic budget adjustment
REDUNDANCY_FACTOR = 5
# Per-subtask interaction budget (prevents early-step looping)
BASE_REMAINING_INTERACTIONS = 10

# Views
AXONOMETRIC_VIEWS = {"front_top", "back_bottom"}
STANDARD_VIEWS = {"front", "back", "left", "right", "top", "bottom", "dashboard"}

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_file(path):
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

def load_system_prompt():
    """
    统一读取与规范化 system prompt，并在此处唯一地追加后缀。
    - 移除 BOM：utf-8-sig
    - 统一换行：\n
    - 去除末尾空白
    - 追加一次性后缀，不在模型内部再追加
    """
    raw = Path(SYSTEM_PROMPT_FILE).read_text(encoding='utf-8-sig')
    norm = raw.replace('\r\n', '\n').replace('\r', '\n').rstrip()
    suffix = "\nYou should reason internally but keep the reasoning minimal. Focus on producing the final answer only. Avoid unnecessary internal deliberation."
    return norm + suffix

def parse_model_output(output_text):
    """
    Parses the model output to extract the action.
    Expected format: ActionName(coord=[x, y], params=[...])
    Handles unquoted strings and '*' in params.
    """
    # Check for multiple actions
    matches = list(re.finditer(r"Action:\s*(\w+)\s*\((.*?)\)", output_text, re.DOTALL))
    if not matches:
        return None
    
    has_multiple = len(matches) > 1
    match = matches[0]
    
    action_name = match.group(1)
    args_str = match.group(2)
    
    coord = None
    params = []
    
    # Extract coord
    coord_match = re.search(r"coord\s*=\s*\[([^\]]+)\]", args_str)
    if coord_match:
        coord_content = coord_match.group(1)
        try:
            coord = [int(x.strip()) for x in coord_content.split(',')]
        except ValueError:
            print(f"Error parsing coord: {coord_content}")
            coord = None

    # Extract params
    params_match = re.search(r"params\s*=\s*\[([^\]]*)\]", args_str)
    if params_match:
        params_content = params_match.group(1).strip()
        if params_content:
            items = [item.strip() for item in params_content.split(',')]
            for item in items:
                if item.isdigit():
                    params.append(int(item))
                elif item == '*':
                    params.append('*')
                else:
                    # Handle quotes if present, otherwise take as string
                    if (item.startswith('"') and item.endswith('"')) or (item.startswith("'") and item.endswith("'")):
                        params.append(item[1:-1])
                    else:
                        params.append(item)
    
    return {
        "action": action_name,
        "coord": coord,
        "params": params,
        "has_multiple": has_multiple
    }

def is_point_in_bbox(point, bbox_entry):
    if not point or not bbox_entry or len(bbox_entry) != 6:
        return False
        
    x_abs, y_abs, w_abs, h_abs, img_w, img_h = bbox_entry
    
    xmin = (x_abs / img_w) * 1000
    ymin = (y_abs / img_h) * 1000
    xmax = ((x_abs + w_abs) / img_w) * 1000
    ymax = ((y_abs + h_abs) / img_h) * 1000
    
    px, py = point
    return xmin <= px <= xmax and ymin <= py <= ymax

def get_shortest_distance(state_machine, start_state, goal_state):
    """
    Calculates the shortest path distance (BFS) from start_state to goal_state.
    Returns float('inf') if unreachable.
    """
    if start_state == goal_state:
        return 0
        
    adj = {}
    states_data = state_machine.get("states", {})
    for s_name, s_data in states_data.items():
        adj[s_name] = []
        transitions = s_data.get("on", {})
        for event_type, trans_list in transitions.items():
            for trans in trans_list:
                if trans.get("next_state"):
                    adj[s_name].append(trans.get("next_state"))
                    
    queue = deque([(start_state, 0)])
    visited = {start_state}
    
    while queue:
        curr, dist = queue.popleft()
        if curr == goal_state:
            return dist
        
        if curr in adj:
            for nxt in adj[curr]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, dist + 1))
                    
    return float('inf')

def _normalize_view_name(view_name: str) -> str:
    return str(view_name).replace("(locked)", "")

def _immediate_closure(state_machine, state_name):
    """Follow deterministic immediate transitions (first one) until stable."""
    curr = state_name
    visited = {curr}
    while True:
        states = state_machine.get("states", {})
        state_data = states.get(curr)
        if not state_data:
            return curr

        transitions_map = state_data.get("on", {})
        imm_list = transitions_map.get("immediate", [])
        if not imm_list:
            return curr

        nxt = imm_list[0].get("next_state")
        if not nxt:
            return curr

        if nxt in visited:
            return nxt
        curr = nxt
        visited.add(curr)

def _transition_allowed_views(trans, available_views):
    """Return a set of allowed views (normalized) for executing this transition."""
    bbox_list = trans.get("bbox", []) or []
    if bbox_list:
        views = {_normalize_view_name(b.get("view")) for b in bbox_list if b.get("view")}
        if available_views is not None:
            views &= set(available_views)
        return views

    # No bbox: treat as executable in any standard view we have.
    if available_views is None:
        return set(STANDARD_VIEWS)
    return set(available_views) & set(STANDARD_VIEWS)

def _build_action_graph(state_machine, available_views=None):
    """Build action-level graph: each edge represents one model action (excluding immediate)."""
    graph = {}
    states_data = state_machine.get("states", {})
    for s_name, s_data in states_data.items():
        graph.setdefault(s_name, [])
        transitions_map = s_data.get("on", {})

        for group_name, trans_list in transitions_map.items():
            if group_name == "immediate":
                continue
            if not trans_list:
                continue

            for trans in trans_list:
                nxt = trans.get("next_state")
                if not nxt:
                    continue
                final_nxt = _immediate_closure(state_machine, nxt)
                allowed_views = _transition_allowed_views(trans, available_views)
                if not allowed_views:
                    continue
                graph[s_name].append((final_nxt, allowed_views))

    return graph

def _shortest_action_distance(graph, start_state, goal_state):
    if start_state == goal_state:
        return 0, {start_state: 0}

    queue = deque([start_state])
    dist = {start_state: 0}
    while queue:
        curr = queue.popleft()
        for nxt, _views in graph.get(curr, []):
            if nxt not in dist:
                dist[nxt] = dist[curr] + 1
                if nxt == goal_state:
                    return dist[nxt], dist
                queue.append(nxt)
    return float('inf'), dist

def _min_view_switches_on_shortest_path(state_machine, start_state, goal_state, start_view, available_views=None):
    """Compute minimal number of Switch_view actions needed along any shortest action path."""
    start_view = _normalize_view_name(start_view)
    available_norm = None
    if available_views is not None:
        available_norm = {_normalize_view_name(v) for v in available_views}

    graph = _build_action_graph(state_machine, available_norm)
    shortest_len, dist = _shortest_action_distance(graph, start_state, goal_state)
    if shortest_len == float('inf'):
        return float('inf'), float('inf')
    if shortest_len == 0:
        return 0, 0

    dp = {(start_state, start_view): 0}
    for step in range(shortest_len):
        next_dp = {}
        for (s, v), cost in dp.items():
            if dist.get(s) != step:
                continue
            for t, allowed in graph.get(s, []):
                if dist.get(t) != step + 1:
                    continue
                for chosen_view in allowed:
                    add = 0 if chosen_view == v else 1
                    new_cost = cost + add
                    key = (t, chosen_view)
                    if key not in next_dp or new_cost < next_dp[key]:
                        next_dp[key] = new_cost
        dp = next_dp
        if not dp:
            break

    best_k = min((c for (s, _v), c in dp.items() if s == goal_state), default=float('inf'))
    return shortest_len, best_k

def _compute_required_remaining(state_machine, current_state, next_goal_state, current_view, optional_view_list):
    views = {_normalize_view_name(v) for v in (optional_view_list or [])}
    dist, k = _min_view_switches_on_shortest_path(state_machine, current_state, next_goal_state, current_view, views)
    if dist == float('inf') or k == float('inf'):
        return 0
    return int(REDUNDANCY_FACTOR * (dist + k))

def get_optional_views(tool_path):
    """
    Scans tool_path for .png files and returns sorted list of views.
    """
    views = []
    if not os.path.exists(tool_path):
        return ["front_top"]

    for f in os.listdir(tool_path):
        if f.endswith(".png"):
            view_name = f[:-4]
            views.append(view_name)
    
    if "dashboard" in views:
        views.remove("dashboard")
        views.append("dashboard(locked)")
        
    order = ["front", "back", "left", "right", "top", "bottom", "front_top", "back_bottom", "dashboard(locked)"]
    
    sorted_views = []
    for v in order:
        if v in views:
            sorted_views.append(v)
            
    for v in views:
        if v not in sorted_views:
            sorted_views.append(v)
            
    return sorted_views

def check_single_transition(current_state_name, state_machine, action_payload, current_view, target_goal_state=None):
    states = state_machine.get("states", {})
    current_state_data = states.get(current_state_name)
    
    if not current_state_data:
        return None, None, None

    transitions_map = current_state_data.get("on", {})
    user_action = action_payload["action"].lower()
    user_coord = action_payload["coord"]
    user_params = action_payload["params"]

    if user_action == "timed_wait":
        if "timed_wait" in transitions_map:
            trans = transitions_map["timed_wait"][0]
            return trans.get("next_state"), trans.get("transition_description"), None
        return None, None, None

    # Handle view matching for dashboard(locked)
    effective_view = current_view.replace("(locked)", "")

    possible_transitions = []
    
    # Feedback flags
    hit_component_but_wrong_action = False
    hit_component_correct_action_wrong_params = False
    hit_rotation_limit = False

    # 1. First pass: Check for valid transitions
    for group_name, transitions in transitions_map.items():
        if group_name == "immediate" or group_name == "timed_wait":
            continue 

        for trans in transitions:
            # Check Action Name
            if trans.get("atomic_action", "").lower() != user_action:
                continue
            
            # Check Params
            target_params = trans.get("parameter", [])
            norm_user_params = [str(p) for p in user_params]
            norm_target_params = [str(p) for p in target_params]
            
            params_match = True
            if not norm_target_params and not norm_user_params:
                params_match = True
            elif len(norm_user_params) != len(norm_target_params):
                params_match = False
            else:
                for up, tp in zip(norm_user_params, norm_target_params):
                    if tp == "*":
                        continue
                    if "/" in tp:
                        options = tp.split("/")
                        options.append(tp)
                        if up not in options:
                            params_match = False
                            break
                    elif up != tp:
                        params_match = False
                        break
            
            if not params_match:
                # Action matched, but params failed. 
                # Check if coord hits this transition's bbox to set feedback flag
                bbox_list = trans.get("bbox", [])
                for b in bbox_list:
                    if b.get("view") == effective_view:
                        if is_point_in_bbox(user_coord, b.get("coordinate")):
                            
                            # Check for specific rotation limit feedback
                            if user_action == "rotate" and len(target_params) > 1 and len(user_params) > 1:
                                target_extent = str(target_params[1])
                                try:
                                    user_extent = int(user_params[1])
                                    if target_extent != "*" and user_extent > 3:
                                        hit_rotation_limit = True
                                except (ValueError, TypeError):
                                    pass
                            
                            hit_component_correct_action_wrong_params = True
                            break
                continue
            
            # Action & Params matched. Check BBox
            bbox_list = trans.get("bbox", [])
            if not bbox_list:
                # No bbox requirement, this is a match
                possible_transitions.append(trans)
                continue
            
            match_found = False
            for b in bbox_list:
                if b.get("view") == effective_view:
                    if is_point_in_bbox(user_coord, b.get("coordinate")):
                        match_found = True
                        break
            
            if match_found:
                possible_transitions.append(trans)

    # 2. If no valid transition found, check for "Wrong Action" feedback
    if not possible_transitions:
        # Iterate all transitions again to see if we hit a component that supports OTHER actions
        for group_name, transitions in transitions_map.items():
            if group_name == "immediate" or group_name == "timed_wait":
                continue
            for trans in transitions:
                # Skip if action matches (already handled above)
                if trans.get("atomic_action", "").lower() == user_action:
                    continue
                
                bbox_list = trans.get("bbox", [])
                for b in bbox_list:
                    if b.get("view") == effective_view:
                        if is_point_in_bbox(user_coord, b.get("coordinate")):
                            hit_component_but_wrong_action = True
                            break
                if hit_component_but_wrong_action:
                    break
            if hit_component_but_wrong_action:
                break

    # Determine return values
    if not possible_transitions:
        feedback = None
        if hit_rotation_limit:
            feedback = "Beyond the maximum rotation limit, operation invalid."
        elif hit_component_correct_action_wrong_params:
            feedback = f"It seems that this component can be {user_action}ed but not this way."
        elif hit_component_but_wrong_action:
            feedback = f"It seems that this component can't be operated by {user_action}ing."
        return None, None, feedback
    
    if len(possible_transitions) == 1:
        trans = possible_transitions[0]
        return trans.get("next_state"), trans.get("transition_description"), None
    
    # Multiple matches found, prioritize based on distance to goal
    if target_goal_state:
        best_trans = None
        min_dist = float('inf')
        
        for trans in possible_transitions:
            nxt = trans.get("next_state")
            if not nxt:
                continue
            dist = get_shortest_distance(state_machine, nxt, target_goal_state)
            if dist < min_dist:
                min_dist = dist
                best_trans = trans
        
        if best_trans:
            return best_trans.get("next_state"), best_trans.get("transition_description"), None
            
    # Fallback: return the first one if no goal state or distances are equal/inf
    trans = possible_transitions[0]
    return trans.get("next_state"), trans.get("transition_description"), None

def get_transition_chain(current_state, state_machine, action_payload, current_view, target_goal_state=None):
    history = []
    
    next_state, desc, feedback = check_single_transition(current_state, state_machine, action_payload, current_view, target_goal_state)
    
    if not next_state:
        return current_state, [], feedback
        
    history.append({
        "from": current_state,
        "to": next_state,
        "desc": desc
    })
    
    curr = next_state
    visited = {curr}
    
    while True:
        states = state_machine.get("states", {})
        state_data = states.get(curr)
        if not state_data:
            break
            
        transitions_map = state_data.get("on", {})
        if "immediate" in transitions_map and transitions_map["immediate"]:
            imm_trans = transitions_map["immediate"][0]
            nxt = imm_trans.get("next_state")
            desc = imm_trans.get("transition_description")
            
            if nxt:
                history.append({
                    "from": curr,
                    "to": nxt,
                    "desc": desc
                })
                if nxt in visited:
                    break
                curr = nxt
                visited.add(curr)
            else:
                break
        else:
            break
            
    return curr, history, None

def resolve_initial_state(state_machine):
    """Resolve immediate transitions from the initial state before the first action."""
    current_state = state_machine.get("initial_state")
    states = state_machine.get("states", {})
    history = []
    visited = {current_state}

    while True:
        state_data = states.get(current_state)
        if not state_data:
            break

        transitions_map = state_data.get("on", {})
        imm_list = transitions_map.get("immediate", [])
        if not imm_list:
            break

        imm_trans = imm_list[0]
        next_state = imm_trans.get("next_state")
        if not next_state:
            break

        history.append({
            "from": current_state,
            "to": next_state,
            "desc": imm_trans.get("transition_description"),
        })

        if next_state in visited:
            current_state = next_state
            break

        current_state = next_state
        visited.add(current_state)

    if history:
        feedback_parts = []
        initial_state_desc = states.get(history[0]["from"], {}).get("description", "")
        if initial_state_desc:
            feedback_parts.append(f"State: {initial_state_desc}")
        for transition in history:
            feedback_parts.append(f"Transition: {transition['desc']}")
            to_state_desc = states.get(transition["to"], {}).get("description", "")
            feedback_parts.append(f"State: {to_state_desc}")
        feedback = "\n".join(feedback_parts)
    else:
        feedback = states.get(current_state, {}).get("description", "")

    return current_state, history, feedback

def check_passive_unlock(state_machine, action_payload, current_view):
    """
    Checks if the action triggers a passive unlock of the dashboard.
    Condition: Action hits a bbox in current view that is defined in dashboard_bbox.
    """
    dashboard_bbox_list = state_machine.get("dashboard_bbox", [])
    if not dashboard_bbox_list:
        return False

    user_action = action_payload["action"].lower()
    user_coord = action_payload["coord"]
    
    # Passive unlock doesn't apply to Switch_view or Timed_wait
    if user_action == "switch_view" or user_action == "timed_wait":
        return False
    
    # If no coord, cannot hit bbox
    if not user_coord:
        return False

    effective_view = current_view.replace("(locked)", "")

    for b in dashboard_bbox_list:
        if b.get("view") == effective_view:
            if is_point_in_bbox(user_coord, b.get("coordinate")):
                return True
                
    return False

def build_output_file(
    results_dir,
    model_name,
    start_idx,
    end_idx,
    total_items,
    modulus=None,
    random_ratio=100,
    compression=80,
    blur=0,
    occlusion=0,
    history=-1,
    output_name=None,
):
    results_dir = Path(results_dir)
    if output_name:
        output_path = Path(output_name)
        if not output_path.suffix:
            output_path = output_path.with_suffix(".xlsx")
        if output_path.is_absolute():
            return output_path
        return results_dir / output_path

    filename_parts = [f"result_{model_name}"]

    if start_idx != 0 or end_idx != total_items:
        filename_parts.append(f"{start_idx}_{end_idx}")

    if modulus is not None:
        filename_parts.append(f"mod{modulus}")
    if random_ratio < 100:
        filename_parts.append(f"rand{int(random_ratio)}")
    if compression != 80:
        filename_parts.append(f"comp{compression}")
    if blur > 0:
        filename_parts.append(f"blur{blur}")
    if occlusion > 0:
        filename_parts.append(f"occ{occlusion}")
    if history != -1:
        filename_parts.append(f"hist{history}")

    output_filename = "_".join(filename_parts) + ".xlsx"
    return results_dir / output_filename


def generate_response_with_empty_retry(model_module, system_prompt, messages, image_path, max_attempts=3, **kwargs):
    max_attempts = max(1, int(max_attempts))
    last_response = ""

    for attempt in range(1, max_attempts + 1):
        response = model_module.generate_response(system_prompt, messages, image_path, **kwargs)
        last_response = "" if response is None else response

        if str(last_response).strip():
            if attempt > 1:
                print(f"Received non-empty model response after {attempt} attempts.")
            return last_response

        if attempt < max_attempts:
            print(f"Empty model response received. Retrying ({attempt + 1}/{max_attempts})...")

    print(f"Empty model response after {max_attempts} attempts; keeping empty response for existing parse handling.")
    return last_response


def run_benchmark(model_name="gpt_5_mini", start_idx=0, end_idx=None, modulus=None, random_ratio=100, compression=80, blur=0, occlusion=0, history=-1, output_name=None):
    if modulus is not None and random_ratio != 100:
        print("Error: --modulus and --random are mutually exclusive.")
        sys.exit(1)

    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)

    print("Loading QA data...")
    try:
        qa_data = load_json(QA_FILE)
    except FileNotFoundError:
        print(f"QA file not found at {QA_FILE}")
        return

    total_items = len(qa_data)
    if end_idx is None or end_idx > total_items:
        end_idx = total_items
    if start_idx < 0:
        start_idx = 0
        
    print(f"Task range: [{start_idx}, {end_idx}) / Total: {total_items}")
    if modulus:
        print(f"Sampling mode: Only processing IDs where id % {modulus} == 0")
    if random_ratio < 100:
        print(f"Random sampling: {random_ratio}% of items (seed=42)")

    output_file = build_output_file(
        RESULTS_DIR,
        model_name,
        start_idx,
        end_idx,
        total_items,
        modulus=modulus,
        random_ratio=random_ratio,
        compression=compression,
        blur=blur,
        occlusion=occlusion,
        history=history,
        output_name=output_name,
    )
    print(f"Output file: {output_file}")

    # Resume logic
    results = []
    processed_ids = set()
    
    if os.path.exists(output_file):
        try:
            print("Found existing output file, loading progress...")
            existing_df = pd.read_excel(output_file)
            # Convert NaN to None or empty string if needed, but dict records usually handle it
            results = existing_df.to_dict('records')
            processed_ids = set(existing_df['id'].tolist())
            print(f"Resuming with {len(results)} already processed items.")

            # Cleanup: Remove tail data with connection errors
            original_count = len(results)
            valid_idx = original_count - 1
            while valid_idx >= 0:
                row = results[valid_idx]
                chat_str = row.get('chat', '[]')
                has_error = False
                try:
                    chat_log = json.loads(chat_str)
                    for entry in chat_log:
                        if "Error calling OpenAI API: Connection error." in entry.get('content', ''):
                            has_error = True
                            break
                except:
                    pass
                
                if has_error:
                    print(f"Found corrupted data at index {valid_idx} (ID: {row.get('id')}), removing...")
                    valid_idx -= 1
                else:
                    break
            
            if valid_idx < original_count - 1:
                results = results[:valid_idx+1]
                processed_ids = set(r['id'] for r in results)
                print(f"Truncated results to {len(results)} items. Saving cleaned file...")
                try:
                    df = pd.DataFrame(results)
                    df.to_excel(output_file, index=False)
                except Exception as e:
                    print(f"Failed to save cleaned results: {e}")

        except Exception as e:
            print(f"Error loading existing results: {e}")

    print("Loading System Prompt...")
    try:
        system_prompt = load_system_prompt()
        # 可选调试：确认所有轮次一致
        b = system_prompt.encode('utf-8')
        print(f"[SysPrompt] bytes={len(b)}, sha256={hashlib.sha256(b).hexdigest()[:12]}")
    except FileNotFoundError:
        print(f"System prompt not found at {SYSTEM_PROMPT_FILE}")
        return

    try:
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.append(str(PROJECT_ROOT))
        module_path = "models.api_model_infer"
        model_module = importlib.import_module(module_path)
        if hasattr(model_module, "set_model_name"):
            model_module.set_model_name(model_name)
        print(f"Loaded model module: {module_path}")
    except ImportError as e:
        print(f"Failed to load model '{model_name}': {e}")
        return

    # Slice the data
    target_qa_data = qa_data[start_idx:end_idx]

    if random_ratio < 100:
        random.seed(42)
        total_in_slice = len(target_qa_data)
        keep_count = int(total_in_slice * random_ratio / 100)
        # Random sample indices to keep
        if keep_count < total_in_slice:
            kept_indices = sorted(random.sample(range(total_in_slice), keep_count))
            target_qa_data = [target_qa_data[idx] for idx in kept_indices]
            print(f"Random sampling ({random_ratio}%): Kept {len(target_qa_data)}/{total_in_slice} items.")

    for i, item in enumerate(target_qa_data):
        # Modulus filtering
        if modulus is not None and modulus > 0:
            if item['id'] % modulus != 0:
                continue

        if item['id'] in processed_ids:
            # print(f"Skipping ID {item['id']} (already processed)")
            continue

        print(f"\n=== Test Case {item['id']} ({i + 1}/{len(target_qa_data)}) ===")
        
        tool_rel_path = item["tool_path"]
        tool_path = os.path.join(PROJECT_ROOT, tool_rel_path)
        sm_path = os.path.join(tool_path, "specific_state_machine.json")
        
        if not os.path.exists(sm_path):
            print(f"State machine not found: {sm_path}")
            continue
            
        state_machine = load_json(sm_path)
        
        current_view = "front_top"
        optional_view_list = get_optional_views(tool_path)
        
        max_interactions = item["max_interactions"]
        remaining_interactions = BASE_REMAINING_INTERACTIONS
        dashboard_budget_added = False
        interaction_steps = 0
        current_state, initial_transition_chain, last_feedback = resolve_initial_state(state_machine)
        
        goal_state_list = item["goal_state"]
        current_goal_idx = 0
        
        user_question_list = item["question"]
        current_question_idx = 0
        
        chat_history = []
        
        states_data = state_machine.get("states", {})
        
        success = False
        initial_states_visited = [t["to"] for t in initial_transition_chain] or [current_state]
        for sv in initial_states_visited:
            if current_goal_idx < len(goal_state_list):
                if sv == goal_state_list[current_goal_idx]:
                    print(f"Goal '{sv}' reached by initial immediate transition!")
                    current_goal_idx += 1
                    current_question_idx += 1

                    if current_goal_idx < len(goal_state_list):
                        next_goal = goal_state_list[current_goal_idx]
                        required = _compute_required_remaining(
                            state_machine,
                            current_state,
                            next_goal,
                            current_view,
                            optional_view_list,
                        )
                        remaining_interactions = max(remaining_interactions, required)

        if current_goal_idx >= len(goal_state_list):
            print("All goals completed by initial immediate transition!")
            success = True
        
        while not success and interaction_steps < max_interactions and remaining_interactions > 0:
            print(f"--- Step {interaction_steps + 1} ---")
            print(f"View: {current_view}")
            print(f"State: {current_state}, Goal: {goal_state_list[current_goal_idx] if current_goal_idx < len(goal_state_list) else 'Done'}")
            print(f"Budget: remaining_interactions={remaining_interactions}, total={interaction_steps}/{max_interactions}")
            
            current_instruction = user_question_list[current_question_idx] if current_question_idx < len(user_question_list) else "Task Completed"
            
            user_prompt_dict = {
                "optional_view_list": optional_view_list,
                "current_view": current_view,
                "feedback": last_feedback,
                "instruction": current_instruction
            }
            
            # Fix image loading for dashboard(locked)
            view_to_load = current_view.replace("(locked)", "")
            image_filename = f"{view_to_load}.png"
            image_path = os.path.join(tool_path, image_filename)
            
            messages = []
            
            # Apply history limit
            if history == -1:
                turns_to_include = chat_history
            else:
                if history == 0:
                    turns_to_include = []
                else:
                    turns_to_include = chat_history[-history:]

            for turn in turns_to_include:
                u_msg = f"[Optional Views]: {turn['optional_view_list']}\n[Current View]: {turn['current_view']}\n[Environment Feedback]: {turn['feedback']}\n[Instruction]: {turn['instruction']}"
                # 历史 user 一律使用多模态列表结构（即使无图片）
                messages.append({"role": "user", "content": [{"type": "text", "text": u_msg}]})
                messages.append({"role": "assistant", "content": turn['response']})

            current_u_msg = f"[Optional Views]: {optional_view_list}\n[Current View]: {current_view}\n[Environment Feedback]: {last_feedback}\n[Instruction]: {current_instruction}"
            # 当前 user 同样使用多模态列表结构，图片由模型层追加
            messages.append({"role": "user", "content": [{"type": "text", "text": current_u_msg}]})
            
            try:
                response = generate_response_with_empty_retry(
                    model_module,
                    system_prompt,
                    messages,
                    image_path,
                    max_attempts=3,
                    compression=compression,
                    blur=blur,
                    occlusion=occlusion,
                )
            except Exception as e:
                print(f"Model error: {e}")
                break
            
            if response and "Error calling OpenAI API: Connection error." in response:
                print("Error: Continuous connection failures detected. Stopping benchmark.")
                if results:
                    try:
                        df = pd.DataFrame(results)
                        df.to_excel(output_file, index=False)
                        print(f"Saved {len(results)} items before exiting.")
                    except Exception as e:
                        print(f"Failed to save before exiting: {e}")
                sys.exit(1)

            print(f"Action: {response}")

            # Count every model action towards budgets
            interaction_steps += 1
            remaining_interactions -= 1
            
            action_data = parse_model_output(response)
            
            turn_record = {
                "optional_view_list": list(optional_view_list),
                "current_view": current_view,
                "feedback": last_feedback,
                "instruction": current_instruction,
                "response": response,
                "current_state_before": current_state,
                "current_state_after": None,
                "transitions": []
            }
            
            if not action_data:
                print("Parse failed.")
                chat_history.append(turn_record)
                last_feedback = "Invalid Action Format."
                continue
                
            
            action_name = action_data["action"].lower()
            params = action_data["params"]
            coord = action_data["coord"]
            
            view_changed = False
            passive_unlocked = False

            # C. Multiple Actions Warning
            if action_data.get("has_multiple"):
                print("Warning: Multiple actions detected.")
                last_feedback = "System Notification: Multiple actions detected. Only the first atomic action is executed."
                # We continue execution of the first action, but the feedback will be overwritten if other errors occur.
                # To preserve this warning, we should prepend it or handle it carefully.
                # For now, let's set it as initial feedback part.
                multi_action_warning = "System Notification: Multiple actions detected. Only the first atomic action is executed.\n"
            else:
                multi_action_warning = ""

            # B. Missing Coordinates Check
            spatial_actions = ["press", "rotate", "push", "pull", "grasp"]
            if action_name in spatial_actions and not coord:
                print(f"Action rejected: {action_name} missing coordinates")
                last_feedback = f"{multi_action_warning}System Notification: Action '{action_data['action']}' requires coordinates but none were provided."
                turn_record["current_state_after"] = current_state
                chat_history.append(turn_record)
                continue

            # A. Parameter Validity Check
            param_error = None
            if action_name == "press":
                if len(params) != 1 or params[0] not in [0, 1, 2]:
                    param_error = f"Invalid params for Press: {params}."
            elif action_name == "rotate":
                if len(params) != 2:
                    param_error = f"Invalid params for Rotate: {params}."
                else:
                    if params[0] not in [0, 1, '*']:
                        param_error = f"Invalid direction for Rotate: {params[0]}."
                    # extent can be int or '*'
            elif action_name == "push" or action_name == "pull":
                if len(params) != 1 or params[0] not in [0, 1, 2, 3, 4]:
                    param_error = f"Invalid params for {action_data['action']}: {params}."
            elif action_name == "grasp":
                if len(params) != 1 or params[0] not in [0, 1]:
                    param_error = f"Invalid params for Grasp: {params}."
            
            if param_error:
                print(f"Action rejected: {param_error}")
                last_feedback = f"{multi_action_warning}System Notification: {param_error}"
                turn_record["current_state_after"] = current_state
                chat_history.append(turn_record)
                continue

            # 0. Check Axonometric View Constraint
            if current_view in ["front_top", "back_bottom"] and action_name != "switch_view":
                print(f"Action rejected: {action_name} in {current_view}")
                last_feedback = (f"{multi_action_warning}System Notification: Action '{action_data['action']}' rejected. "
                                 f"You are currently in an axonometric view ('{current_view}'). "
                                 "As stated in the system prompt, you cannot perform any physical actions (Press, Rotate, etc.) in this view. "
                                 "You can only use 'Switch_view' to change to a standard view (front, top, etc.) before interacting.")
                turn_record["current_state_after"] = current_state
                chat_history.append(turn_record)
                continue

            # 0.5 Check Coordinate Bounds
            if coord:
                if len(coord) == 2:
                    x, y = coord
                    if not (0 <= x <= 1000 and 0 <= y <= 1000):
                        print(f"Action rejected: Coordinates out of bounds {coord}")
                        last_feedback = (f"{multi_action_warning}System Notification: Action rejected. "
                                         f"Coordinates {coord} are out of bounds. "
                                         "Coordinates must be integers between 0 and 1000.")
                        turn_record["current_state_after"] = current_state
                        chat_history.append(turn_record)
                        continue
            
            # 1. Check Passive Unlock
            if "dashboard(locked)" in optional_view_list:
                if check_passive_unlock(state_machine, action_data, current_view):
                    print("Passive Unlock Triggered!")
                    optional_view_list.remove("dashboard(locked)")
                    optional_view_list.append("dashboard")

                    if not dashboard_budget_added:
                        remaining_interactions += REDUNDANCY_FACTOR
                        dashboard_budget_added = True
                    # Do NOT execute transition
                    passive_unlocked = True
                    last_feedback = "The coord of this action is within the dashboard view, dashboard view was unlocked. Since this action triggered passive unlock, the action was not executed. Please switch to the dashboard view and then perform the interaction."
                    
                    # Update record
                    turn_record["current_state_after"] = current_state
                    chat_history.append(turn_record)
                    continue # Skip rest of loop

            if action_name == "switch_view":
                if params and len(params) > 0:
                    target = params[0]
                    
                    # Check if trying to switch to dashboard while locked
                    if (target == "dashboard" or target == "dashboard(locked)") and "dashboard(locked)" in optional_view_list:
                        active_unlock_success = False
                        if coord:
                             # Check against dashboard_bbox
                             dashboard_bbox_list = state_machine.get("dashboard_bbox", [])
                             effective_view = current_view.replace("(locked)", "")
                             for b in dashboard_bbox_list:
                                if b.get("view") == effective_view:
                                    if is_point_in_bbox(coord, b.get("coordinate")):
                                        active_unlock_success = True
                                        break
                        
                        if active_unlock_success:
                            print("Active Unlock Triggered!")
                            optional_view_list.remove("dashboard(locked)")
                            optional_view_list.append("dashboard")
                            current_view = "dashboard"
                            view_changed = True

                            if not dashboard_budget_added:
                                remaining_interactions += REDUNDANCY_FACTOR
                                dashboard_budget_added = True
                            last_feedback = "The dashboard view has been successfully unlocked, and view switched to dashboard."
                        else:
                            # Failed to unlock
                            print("Switch view to dashboard failed (Locked).")
                            if coord:
                                last_feedback = "The coordinates are not within the range of the dashboard. Unlocking the dashboard view has failed."
                            else:
                                last_feedback = "Warning: you haven't unlocked the dashboard view\n" + states_data.get(current_state, {}).get("description", "")
                            
                            turn_record["current_state_after"] = current_state
                            chat_history.append(turn_record)
                            continue
                            
                    elif target in optional_view_list:
                        current_view = target
                        view_changed = True
            
            # Determine current target goal state
            target_goal_state = None
            if current_goal_idx < len(goal_state_list):
                target_goal_state = goal_state_list[current_goal_idx]

            next_state, transition_chain, feedback_override = get_transition_chain(current_state, state_machine, action_data, current_view, target_goal_state)
            
            turn_record["current_state_after"] = next_state
            turn_record["transitions"] = transition_chain
            chat_history.append(turn_record)
            
            if not transition_chain:
                if view_changed:
                    if "Warning" not in last_feedback: # Don't overwrite warning
                         last_feedback = f"{multi_action_warning}Switched view to {current_view}."
                else:
                    if "Warning" not in last_feedback:
                        if action_name == "timed_wait":
                            last_feedback = f"{multi_action_warning}System Notification: Waiting had no effect. It seems there are no functions currently requiring waiting to be triggered."
                        elif feedback_override:
                            # Use the specific feedback from check_single_transition
                            last_feedback = f"{multi_action_warning}System Notification: {feedback_override}"
                        else:
                            base_desc = states_data.get(current_state, {}).get("description", "")
                            last_feedback = (f"{multi_action_warning}{base_desc}\n(System Notification: The action '{action_data['action']}' was executed but triggered no state change. "
                                             "Please verify if the coordinates are accurate for the target object in the current view, "
                                             "or if the action parameters match the requirements.)")
            else:
                current_state = next_state
                fb_parts = []
                if multi_action_warning:
                    fb_parts.append(multi_action_warning.strip())
                for t in transition_chain:
                    fb_parts.append(f"Transition: {t['desc']}")
                    to_state_desc = states_data.get(t['to'], {}).get("description", "")
                    fb_parts.append(f"State: {to_state_desc}")
                last_feedback = "\n".join(fb_parts)
                
                states_visited = [t['to'] for t in transition_chain]
                for sv in states_visited:
                    if current_goal_idx < len(goal_state_list):
                        if sv == goal_state_list[current_goal_idx]:
                            print(f"Goal '{sv}' reached!")
                            current_goal_idx += 1
                            current_question_idx += 1

                            # Update per-subtask remaining interactions for next goal
                            if current_goal_idx < len(goal_state_list):
                                next_goal = goal_state_list[current_goal_idx]
                                required = _compute_required_remaining(
                                    state_machine,
                                    current_state,
                                    next_goal,
                                    current_view,
                                    optional_view_list,
                                )
                                remaining_interactions = max(remaining_interactions, required)
                
                if current_goal_idx >= len(goal_state_list):
                    print("All goals completed!")
                    success = True
                    break
        
        qa_info = item.copy()
        del qa_info['id']
        
        export_history = []
        for turn in chat_history:
            export_history.append({
                "role": "user",
                "content": f"[Optional Views]: {turn['optional_view_list']}\n[Current View]: {turn['current_view']}\n[Environment Feedback]: {turn['feedback']}\n[Instruction]: {turn['instruction']}"
            })
            export_history.append({
                "role": "assistant",
                "content": turn['response'],
                "current_state": turn['current_state_after'],
                "state_transition": turn['transitions']
            })
            
        result_row = {
            "id": item['id'],
            "QA_info": json.dumps(qa_info, ensure_ascii=False),
            "chat": json.dumps(export_history, ensure_ascii=False)
        }
        results.append(result_row)
        
        # Immediate save after each item
        df = pd.DataFrame(results)
        try:
            df.to_excel(output_file, index=False)
            print(f"  [Auto-Save] Saved current item to {output_file}")
        except Exception as e:
            print(f"  [Auto-Save] Failed: {e}")

    # Final save
    df = pd.DataFrame(results)
    try:
        df.to_excel(output_file, index=False)
        print(f"Final results saved to {output_file}")
    except Exception as e:
        print(f"Failed to save Excel: {e}")
        csv_file = str(output_file).replace(".xlsx", ".csv")
        df.to_csv(csv_file, index=False)
        print(f"Saved to CSV instead: {csv_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run VLM Benchmark")
    parser.add_argument("--model", type=str, default="gpt_5_mini", help="Model name")
    parser.add_argument("--start", type=int, default=0, help="Start index (0-based)")
    parser.add_argument("--end", type=int, default=None, help="End index (exclusive)")
    parser.add_argument("--modulus", type=int, default=None, help="Sampling modulus (only run id modulo modulus == 0)")
    parser.add_argument("--random", type=float, default=100, help="Random percentage (0-100, default 100)")
    parser.add_argument("--compression", type=int, default=80, help="JPEG compression quality (1-100, default 80)")
    parser.add_argument("--blur", type=float, default=0, help="Gaussian blur sigma (default 0)")
    parser.add_argument("--occlusion", type=float, default=0, help="Occlusion ratio (0-1, default 0)")
    parser.add_argument("--history", type=int, default=-1, help="History length (-1=infinite, 0=none)")
    parser.add_argument("--output-file", type=str, default=None, help="Output Excel file name or path. Defaults to automatic naming.")
    args = parser.parse_args()
    
    run_benchmark(args.model, args.start, args.end, args.modulus, args.random, args.compression, args.blur, args.occlusion, args.history, args.output_file)
