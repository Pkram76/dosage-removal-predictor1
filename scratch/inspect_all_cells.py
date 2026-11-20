import json

def inspect_notebook(path, cell_indices):
    with open(path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    print(f"==================== {path} ====================")
    for i in cell_indices:
        if i < len(nb['cells']):
            c = nb['cells'][i]
            ctype = c.get('cell_type', 'unknown')
            print(f"\n--- CELL {i} ({ctype}) ---")
            print("".join(c.get('source', [])))
            outs = c.get('outputs', [])
            if outs:
                print("--- OUTPUTS ---")
                for o in outs:
                    if 'text' in o:
                        print("".join(o['text']))
                    if 'data' in o:
                        if 'text/plain' in o['data']:
                            print("".join(o['data']['text/plain']))

inspect_notebook('Silversol_Pb_workflow.ipynb', [11, 12, 13, 14, 15, 16, 17, 18])
inspect_notebook('c28_complete_verified_workflow_six_point.ipynb', [5, 6, 7, 8, 11, 14, 15, 20, 21])
