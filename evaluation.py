import pandas as pd
import json
import os
import re
import numpy as np
import argparse
from pathlib import Path
from collections import deque

PROJECT_ROOT = Path(__file__).parent 


target_file_name_list = []


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def parse_action_from_text(text):
    """Parse an action from model output."""
    matches = list(re.finditer(r"Action:[\s\*]*(\w+)\s*\((.*?)\)", text, re.DOTALL))
    if not matches:
        return None
    
    match = matches[0]
    action_name = match.group(1)
    args_str = match.group(2)
    
    coord = None
    coord_match = re.search(r"coord\s*=\s*\[([^\]]+)\]", args_str)
    if coord_match:
        try:
            coord = [int(x.strip()) for x in coord_match.group(1).split(',')]
        except:
            coord = None
            
    return {"action": action_name, "coord": coord}

def is_point_in_bbox(point, bbox_entry):
    """Check whether a point lies inside a bounding box."""
    if not point or not bbox_entry or len(bbox_entry) != 6:
        return False
    x_abs, y_abs, w_abs, h_abs, img_w, img_h = bbox_entry
    xmin = (x_abs / img_w) * 1000
    ymin = (y_abs / img_h) * 1000
    xmax = ((x_abs + w_abs) / img_w) * 1000
    ymax = ((y_abs + h_abs) / img_h) * 1000
    px, py = point
    return xmin <= px <= xmax and ymin <= py <= ymax

def get_optimal_state_set(state_machine, start_state, goal_states):
    """Return states on an optimal path to the goal."""
    optimal_states = set()
    current_start = start_state
    
    adj = {}
    states_data = state_machine.get("states", {})
    for s_name, s_data in states_data.items():
        adj[s_name] = []
        transitions = s_data.get("on", {})
        for event_type, trans_list in transitions.items():
            for trans in trans_list:
                if trans.get("next_state"):
                    adj[s_name].append(trans.get("next_state"))

    for goal in goal_states:
        queue = deque([(current_start, [current_start])])
        visited = {current_start}
        found = False
        
        while queue:
            curr, path = queue.popleft()
            if curr == goal:
                optimal_states.update(path)
                current_start = goal
                found = True
                break
            
            if curr in adj:
                for nxt in adj[curr]:
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append((nxt, path + [nxt]))
        
        if not found:
            return set()

    return optimal_states

def get_shortest_distance(state_machine, start_state, goal_state):
    """Return the BFS distance between two states."""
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

def evaluate_single_episode(row, project_root):
    try:
        qa_info = json.loads(row['QA_info'])
        chat_history = json.loads(row['chat'])
    except Exception as e:
        return None

    l_opt = qa_info.get("optimal_step", 0) 

    tool_rel_path = qa_info["tool_path"]
    sm_path = project_root / tool_rel_path / "specific_state_machine.json"
    
    if not sm_path.exists():
        tool_rel_path_fix = tool_rel_path.replace("\\", "/")
        sm_path = project_root / tool_rel_path_fix / "specific_state_machine.json"
        
    if not sm_path.exists():
        print(f"State machine missing: {sm_path}")
        return None
        
    state_machine = load_json(sm_path)

    goal_state_list = qa_info["goal_state"]
    initial_state = state_machine.get("initial_state")
    
    goals_achieved_count = 0
    current_goal_idx = 0
    
    actual_states = [initial_state]
    actions_executed = [] 
    
    current_state_tracker = initial_state
    current_goal_idx_tracker = 0
    
    last_success_action_idx = -1

    for entry in chat_history:
        if entry['role'] == 'assistant':
            transitions = entry.get('state_transition', [])
            states_visited_this_turn = []
            
            if transitions:
                for t in transitions:
                    if 'to' in t:
                        states_visited_this_turn.append(t['to'])
            else:
                if 'current_state' in entry and entry['current_state']:
                    states_visited_this_turn.append(entry['current_state'])

            actual_states.extend(states_visited_this_turn)
            
            goal_achieved_this_turn = False
            for s in states_visited_this_turn:
                if current_goal_idx < len(goal_state_list):
                    if s == goal_state_list[current_goal_idx]:
                        goals_achieved_count += 1
                        current_goal_idx += 1
                        goal_achieved_this_turn = True
            
            content = entry.get('content', '')
            parsed = parse_action_from_text(content)
            
            transitions = entry.get('state_transition', [])
            is_valid_transition = len(transitions) > 0
            
            next_state_from_history = entry.get('current_state')
            
            if parsed:
                actions_executed.append({
                    "parsed": parsed,
                    "transitions": transitions,
                    "is_valid_transition": is_valid_transition,
                    "view_before": None,
                    "state_before": current_state_tracker,
                    "current_goal_idx": current_goal_idx_tracker,
                    "state_after": next_state_from_history
                })
                
                if goal_achieved_this_turn:
                    last_success_action_idx = len(actions_executed) - 1
            
            if next_state_from_history:
                current_state_tracker = next_state_from_history
            
            if current_goal_idx_tracker < len(goal_state_list):
                if current_state_tracker == goal_state_list[current_goal_idx_tracker]:
                    current_goal_idx_tracker += 1

    action_idx = 0
    for i, entry in enumerate(chat_history):
        if entry['role'] == 'user' and action_idx < len(actions_executed):
            view_match = re.search(r"\[Current View\]:\s*([^\n]+)", entry['content'])
            if view_match:
                actions_executed[action_idx]['view_before'] = view_match.group(1).strip()
            action_idx += 1

    success = (goals_achieved_count == len(goal_state_list))
    ssr = goals_achieved_count / len(goal_state_list) if len(goal_state_list) > 0 else 0

    l_act = len(actions_executed)
    
    if success and l_opt > 0:
        spl = float(l_opt) / max(l_act, l_opt)
    else:
        spl = 0.0
        
    opt_states_set = get_optimal_state_set(state_machine, initial_state, goal_state_list)
    act_states_set = set(actual_states)
    
    if not opt_states_set or not act_states_set:
        state_f1 = 0.0
    else:
        intersection = len(opt_states_set.intersection(act_states_set))
        precision = intersection / len(act_states_set)
        recall = intersection / len(opt_states_set)
        if precision + recall == 0:
            state_f1 = 0.0
        else:
            state_f1 = 2 * (precision * recall) / (precision + recall)

    valid_interaction_count = 0 
    target_interaction_count = 0 
    spatial_actions = ["press", "rotate", "push", "pull", "grasp"]
    total_spatial_actions = 0
    
    view_switch_count = 0
    
    all_bboxes = []
    for s_name, s_data in state_machine.get("states", {}).items():
        for t_list in s_data.get("on", {}).values():
            for t in t_list:
                if "bbox" in t:
                    all_bboxes.extend(t["bbox"])

    for act in actions_executed:
        aname = act['parsed']['action'].lower()
        coord = act['parsed']['coord']
        view = act['view_before']
        
        if aname in spatial_actions:
            total_spatial_actions += 1
            if coord and view:
                hit_any = False
                view_clean = view.replace("(locked)", "")
                for b in all_bboxes:
                    if b.get("view") == view_clean and is_point_in_bbox(coord, b.get("coordinate")):
                        hit_any = True
                        break
                if hit_any:
                    valid_interaction_count += 1
                
                curr_goal_idx = act['current_goal_idx']
                if curr_goal_idx < len(goal_state_list):
                    target_goal_state = goal_state_list[curr_goal_idx]
                    curr_state = act['state_before']
                    
                    dist_curr = get_shortest_distance(state_machine, curr_state, target_goal_state)
                    
                    target_bboxes = []
                    
                    states_data = state_machine.get("states", {})
                    curr_state_data = states_data.get(curr_state, {})
                    transitions_map = curr_state_data.get("on", {})
                    
                    for event_type, trans_list in transitions_map.items():
                        for trans in trans_list:
                            nxt = trans.get("next_state")
                            if nxt:
                                dist_next = get_shortest_distance(state_machine, nxt, target_goal_state)
                                if dist_next < dist_curr:
                                    if "bbox" in trans:
                                        target_bboxes.extend(trans["bbox"])
                    
                    hit_target = False
                    for b in target_bboxes:
                        if b.get("view") == view_clean and is_point_in_bbox(coord, b.get("coordinate")):
                            hit_target = True
                            break
                    
                    if hit_target:
                        target_interaction_count += 1
        
        if aname == "switch_view":
            view_switch_count += 1

    eir = valid_interaction_count / total_spatial_actions if total_spatial_actions > 0 else 1.0 
    tir = target_interaction_count / total_spatial_actions if total_spatial_actions > 0 else 1.0 
    
    vsps = None
    if goals_achieved_count > 0 and last_success_action_idx >= 0:
        relevant_switches = 0
        for i in range(last_success_action_idx + 1):
            if actions_executed[i]['parsed']['action'].lower() == "switch_view":
                relevant_switches += 1
        vsps = relevant_switches / goals_achieved_count

    invalid_ops = 0
    total_ops = len(actions_executed)
    
    for i, act in enumerate(actions_executed):
        aname = act['parsed']['action'].lower()
        
        is_null = False
        if not act['is_valid_transition']:
            if aname not in ["switch_view", "timed_wait"]: 
                is_null = True
        
        is_repetitive = False
        if i > 0:
            prev = actions_executed[i-1]
            if prev['parsed']['action'] == act['parsed']['action'] and \
               prev['parsed']['coord'] == act['parsed']['coord'] and \
               not act['is_valid_transition']:
               is_repetitive = True
        
        is_dangerous = False
        state_after = act.get('state_after')
        if state_after and "error" in state_after.lower():
            is_dangerous = True
               
        if is_null or is_repetitive or is_dangerous:
            invalid_ops += 1
            
    eer = (total_ops - invalid_ops) / total_ops if total_ops > 0 else 0.0

    return {
        "id": row['id'],
        "SR": 1 if success else 0,
        "SSR": ssr,
        "SPL": spl,
        "State_F1": state_f1,
        "EIR": eir,
        "TIR": tir,
        "VSPS": vsps,
        "EER": eer,
        "raw_view_switch_count": view_switch_count,
        "raw_goals_achieved_count": goals_achieved_count
    }

def evaluate_file(target_file_name):
    result_dir = PROJECT_ROOT / "results"
    
    if target_file_name.lower().endswith(".xlsx"):
        target_file_name = target_file_name[:-5]
    elif target_file_name.lower().endswith(".csv"):
        target_file_name = target_file_name[:-4]

    xlsx_path = result_dir / f"{target_file_name}.xlsx"
    csv_path = result_dir / f"{target_file_name}.csv"
    
    df = None
    file_used = None

    if xlsx_path.exists():
        print(f"Loading XLSX: {xlsx_path}")
        df = pd.read_excel(xlsx_path)
        file_used = xlsx_path
    elif csv_path.exists():
        print(f"Loading CSV: {csv_path}")
        try:
            df = pd.read_csv(csv_path)
        except:
            df = pd.read_csv(csv_path, encoding='gbk')
        file_used = csv_path
    else:
        print(f"Target file {target_file_name} not found in {result_dir}.")
        return

    metrics_list = []
    
    print(f"Evaluating {len(df)} episodes...")
    for idx, row in df.iterrows():
        m = evaluate_single_episode(row, PROJECT_ROOT)
        if m:
            metrics_list.append(m)
            
    if not metrics_list:
        print("No valid metrics calculated.")
        return
        
    results_df = pd.DataFrame(metrics_list)
    
    print("\n=== Evaluation Report ===")
    print(f"Total Episodes: {len(results_df)}")
    print(f"Success Rate (SR): {results_df['SR'].mean():.2%}")
    print(f"Sub-task SR (SSR): {results_df['SSR'].mean():.2%}")
    print(f"SPL: {results_df['SPL'].mean():.4f}")
    print(f"State-F1: {results_df['State_F1'].mean():.4f}")
    print(f"Effective Interaction Rate (EIR): {results_df['EIR'].mean():.2%}")
    print(f"Target Interaction Rate (TIR): {results_df['TIR'].mean():.2%}")
    print(f"View Switches Per Success (VSPS): {results_df['VSPS'].mean():.2f}")
    print(f"Effective Exploration Rate (EER): {results_df['EER'].mean():.2%}")
    
    total_vs = results_df['raw_view_switch_count'].sum()
    total_goals = results_df['raw_goals_achieved_count'].sum()
    num_episodes = len(results_df)
    
    gvsps_e = (total_vs / total_goals) if (total_goals > 0 and num_episodes > 0) else 0.0
    print(f"Global VSPS per Episode (GVPE): {gvsps_e:.4f}")
    
    output_filename = f"evaluation_{file_used.stem}.xlsx"
    output_dir = result_dir / "evaluation_scores"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / output_filename
    results_df.to_excel(output_path, index=False)
    print(f"\nDetailed metrics saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate VGEBench result files")
    parser.add_argument(
        "files",
        nargs="*",
        help="Result filenames under results/; if omitted, evaluate all XLSX files directly under results/.",
    )
    args = parser.parse_args()

    if args.files:
        files = args.files
    else:
        result_dir = PROJECT_ROOT / "results"
        files = sorted(
            path.name
            for path in result_dir.glob("*.xlsx")
            if not path.name.startswith("evaluation_")
        )

    print(f"Starting evaluation of {len(files)} files...")
    for target_file_name in files:
        print(f"\nProcessing: {target_file_name}")
        evaluate_file(target_file_name)

if __name__ == "__main__":
    main()
