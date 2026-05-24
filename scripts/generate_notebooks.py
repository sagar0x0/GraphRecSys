import nbformat as nbf
import os

os.makedirs("notebooks", exist_ok=True)

def create_notebook(filename, cells):
    nb = nbf.v4.new_notebook()
    nb['cells'] = cells
    with open(filename, 'w') as f:
        nbf.write(nb, f)

# 1. EDA Notebook
cells_eda = [
    nbf.v4.new_markdown_cell("# EDA for KuaiRec Dataset\nExploratory Data Analysis covering interaction distributions, watch ratios, and implicit labels."),
    nbf.v4.new_code_cell("import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\nplt.style.use('seaborn-v0_8-darkgrid')"),
    nbf.v4.new_code_cell("df = pd.read_csv('../data/raw/small_matrix.csv')\ndf.head()"),
    nbf.v4.new_code_cell("df['watch_ratio'] = pd.to_numeric(df['watch_ratio'], errors='coerce')\nsns.histplot(df['watch_ratio'].clip(0, 3), bins=50)\nplt.title('Watch Ratio Distribution')\nplt.show()")
]
create_notebook("notebooks/01_eda.ipynb", cells_eda)

# 2. Model Diagnostics
cells_diag = [
    nbf.v4.new_markdown_cell("# Model Diagnostics\nEvaluating MMoE performance across subgroups to check for systematic bias or fairness issues."),
    nbf.v4.new_code_cell("import pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nimport json\nimport numpy as np"),
    nbf.v4.new_code_cell("with open('../outputs/ranking_metrics.json', 'r') as f:\n    metrics = json.load(f)\n\nprint(json.dumps(metrics, indent=2))")
]
create_notebook("notebooks/02_model_diagnostics.ipynb", cells_diag)

# 3. Calibration
cells_calib = [
    nbf.v4.new_markdown_cell("# Calibration Reliability Diagrams\nVisualizing expected calibration error (ECE) and Platt scaling adjustments for pClick probabilities."),
    nbf.v4.new_code_cell("import matplotlib.pyplot as plt\nimport json\nfrom PIL import Image"),
    nbf.v4.new_code_cell("try:\n    img = Image.open('../outputs/reliability_diagram.png')\n    plt.figure(figsize=(8,6))\n    plt.imshow(img)\n    plt.axis('off')\n    plt.show()\nexcept FileNotFoundError:\n    print('Calibration diagram not yet generated.')")
]
create_notebook("notebooks/03_calibration.ipynb", cells_calib)

# 4. A/B Simulation Results
cells_ab = [
    nbf.v4.new_markdown_cell("# A/B Simulation & Pareto Frontier\nVisualizing multi-objective trade-offs between engagement (click-through rate) and revenue (watch time/value)."),
    nbf.v4.new_code_cell("import matplotlib.pyplot as plt\nimport json\nimport pandas as pd\nfrom PIL import Image"),
    nbf.v4.new_code_cell("try:\n    img = Image.open('../outputs/pareto_frontier.png')\n    plt.figure(figsize=(10,8))\n    plt.imshow(img)\n    plt.axis('off')\n    plt.show()\nexcept FileNotFoundError:\n    print('Pareto frontier not yet generated.')")
]
create_notebook("notebooks/04_ab_results.ipynb", cells_ab)

print("Notebooks successfully generated in notebooks/")
