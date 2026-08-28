import pandas as pd
import json
import os
import re
import numpy as np
import argparse
from pathlib import Path
from collections import deque

# 配置：请修改为你实际的项目根目录路径
PROJECT_ROOT = Path(__file__).parent 


target_file_name_list = []


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def parse_action_from_text(text):
    """从模型回复中提取动作和坐标"""
    # 兼容 Markdown 格式 (如 **Action:**)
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
    """检查点是否在 bbox 内"""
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
    """
    仅用于获取最优路径经过的 '状态集合' (用于计算 State-F1)，
    不再用于计算步数长度(SPL)。
    """
    optimal_states = set()
    current_start = start_state
    
    # 简单的邻接表构建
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
                current_start = goal # 下一阶段从当前目标开始
                found = True
                break
            
            if curr in adj:
                for nxt in adj[curr]:
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append((nxt, path + [nxt]))
        
        if not found:
            return set() # 无法到达

    return optimal_states

def get_shortest_distance(state_machine, start_state, goal_state):
    """
    计算从 start_state 到 goal_state 的最短步数 (BFS)。
    如果不可达，返回 float('inf')。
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

def evaluate_single_episode(row, project_root):
    # 1. 解析数据
    try:
        qa_info = json.loads(row['QA_info'])
        chat_history = json.loads(row['chat'])
    except Exception as e:
        # print(f"Error parsing JSON for ID {row.get('id', 'Unknown')}: {e}")
        return None

    # === 修改点：直接读取 optimal_step ===
    l_opt = qa_info.get("optimal_step", 0) 

    # 加载状态机
    tool_rel_path = qa_info["tool_path"]
    sm_path = project_root / tool_rel_path / "specific_state_machine.json"
    
    # 如果找不到状态机，尝试修补路径 (处理 Windows/Linux 路径分隔符差异)
    if not sm_path.exists():
        # 尝试替换反斜杠
        tool_rel_path_fix = tool_rel_path.replace("\\", "/")
        sm_path = project_root / tool_rel_path_fix / "specific_state_machine.json"
        
    if not sm_path.exists():
        print(f"State machine missing: {sm_path}")
        return None
        
    state_machine = load_json(sm_path)

    # 目标定义
    goal_state_list = qa_info["goal_state"]
    initial_state = state_machine.get("initial_state")
    
    # === 指标计算变量 ===
    goals_achieved_count = 0
    current_goal_idx = 0
    
    # 提取实际轨迹
    actual_states = [initial_state]
    actions_executed = [] 
    
    # 追踪当前状态，用于 TIR 计算
    current_state_tracker = initial_state
    current_goal_idx_tracker = 0
    
    last_success_action_idx = -1

    for entry in chat_history:
        if entry['role'] == 'assistant':
            # 获取本轮经过的所有状态 (包括中间状态)
            transitions = entry.get('state_transition', [])
            states_visited_this_turn = []
            
            if transitions:
                for t in transitions:
                    if 'to' in t:
                        states_visited_this_turn.append(t['to'])
            else:
                # 如果没有 transition 记录 (例如无效动作)，则检查 current_state
                if 'current_state' in entry and entry['current_state']:
                    states_visited_this_turn.append(entry['current_state'])

            # 1. 更新实际经历的状态列表 (用于 State-F1)
            actual_states.extend(states_visited_this_turn)
            
            # 2. 检查是否达成当前目标 (SR/SSR)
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
            
            # 获取动作执行后的状态 (如果有转换)
            next_state_from_history = entry.get('current_state') # 这是转换后的状态
            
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
            
            # 更新 tracker
            if next_state_from_history:
                current_state_tracker = next_state_from_history
            
            # 更新 goal tracker (逻辑同上)
            if current_goal_idx_tracker < len(goal_state_list):
                if current_state_tracker == goal_state_list[current_goal_idx_tracker]:
                    current_goal_idx_tracker += 1

    # 补充 view 信息
    action_idx = 0
    for i, entry in enumerate(chat_history):
        if entry['role'] == 'user' and action_idx < len(actions_executed):
            view_match = re.search(r"\[Current View\]:\s*([^\n]+)", entry['content'])
            if view_match:
                actions_executed[action_idx]['view_before'] = view_match.group(1).strip()
            action_idx += 1

    # === 1. Task Performance (SR, SSR) ===
    success = (goals_achieved_count == len(goal_state_list))
    ssr = goals_achieved_count / len(goal_state_list) if len(goal_state_list) > 0 else 0

    # === 2. Efficiency (SPL, State-F1) ===
    l_act = len(actions_executed)
    
    # SPL: 使用直接读取的 l_opt
    if success and l_opt > 0:
        spl = float(l_opt) / max(l_act, l_opt)
    else:
        spl = 0.0
        
    # State-F1: 仍然需要 BFS 获取最优路径的状态集合 (因为 xlsx 里只给了步数，没给具体经过了哪些状态)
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

    # === 3. Visual Grounding (EIR, TIR, VSPS) ===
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
                # EIR
                hit_any = False
                view_clean = view.replace("(locked)", "")
                for b in all_bboxes:
                    if b.get("view") == view_clean and is_point_in_bbox(coord, b.get("coordinate")):
                        hit_any = True
                        break
                if hit_any:
                    valid_interaction_count += 1
                
                # TIR (New Logic)
                # 1. 确定当前目标状态
                curr_goal_idx = act['current_goal_idx']
                if curr_goal_idx < len(goal_state_list):
                    target_goal_state = goal_state_list[curr_goal_idx]
                    curr_state = act['state_before']
                    
                    # 计算当前到目标的距离
                    dist_curr = get_shortest_distance(state_machine, curr_state, target_goal_state)
                    
                    # 寻找所有能缩短距离的 bbox
                    target_bboxes = []
                    
                    states_data = state_machine.get("states", {})
                    curr_state_data = states_data.get(curr_state, {})
                    transitions_map = curr_state_data.get("on", {})
                    
                    for event_type, trans_list in transitions_map.items():
                        for trans in trans_list:
                            nxt = trans.get("next_state")
                            if nxt:
                                dist_next = get_shortest_distance(state_machine, nxt, target_goal_state)
                                # 如果下一跳距离更短，或者已经是目标状态(dist=0)，则认为是有效路径
                                if dist_next < dist_curr:
                                    if "bbox" in trans:
                                        target_bboxes.extend(trans["bbox"])
                    
                    # 检查是否命中 target_bboxes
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
    # vsps = view_switch_count / goals_achieved_count if goals_achieved_count > 0 else float(view_switch_count)
    # Modified VSPS: Only consider episodes with at least one goal achieved
    # vsps = view_switch_count / goals_achieved_count if goals_achieved_count > 0 else None
    
    vsps = None
    if goals_achieved_count > 0 and last_success_action_idx >= 0:
        relevant_switches = 0
        # Only count switches up to the last successful action
        for i in range(last_success_action_idx + 1):
            if actions_executed[i]['parsed']['action'].lower() == "switch_view":
                relevant_switches += 1
        vsps = relevant_switches / goals_achieved_count

    # === 4. Reasoning (EER) ===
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
        
        # New: Dangerous Transition (State contains "Error")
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
    # 自动寻找 results 目录下的文件，优先读取 xlsx，如果只有 csv 则读取 csv
    result_dir = PROJECT_ROOT / "results"
    
    # 检查并移除扩展名，避免重复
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
        # 有时候 csv 需要指定 encoding 或者 sep
        try:
            df = pd.read_csv(csv_path)
        except:
            df = pd.read_csv(csv_path, encoding='gbk') # 尝试中文编码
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
    
    # New Metric: GVSPS_E (Global View Switches Per Success per Episode)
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
