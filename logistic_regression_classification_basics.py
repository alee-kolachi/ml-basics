import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_curve, auc, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification, make_moons

def load_pima_from_openml_or_local(local_csv="pima-indians-diabetes.csv"):
    try:
        from sklearn.datasets import fetch_openml
        df = fetch_openml(name="pima-indians-diabetes", version=1, as_frame=True)
        X = df.data.values
        y_raw = df.target
        if y_raw.dtype.kind in "OSU":
            y = y_raw.astype(int).values
        else:
            y = y_raw.astype(int).values
        feature_names = list(df.data.columns)
        return X, y, feature_names
    except Exception:
        if os.path.exists(local_csv):
            df = pd.read_csv(local_csv)
            possible_target_cols = ['Outcome', 'target', 'class', 'diabetes']
            target_col = None
            for c in possible_target_cols:
                if c in df.columns:
                    target_col = c
                    break
            if target_col is None:
                target_col = df.columns[-1]
            X = df.drop(columns=[target_col]).values
            y = df[target_col].values.astype(int)
            feature_names = list(df.drop(columns=[target_col]).columns)
            return X, y, feature_names
        else:
            sys.exit(1)

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def cost_and_grad(theta, X, y, reg_lambda=0.0):
    m = X.shape[0]
    theta = theta.reshape(-1)
    y = y.reshape(-1)
    z = X.dot(theta)
    h = sigmoid(z)
    eps = 1e-12
    cost = -(1.0/m) * (y.dot(np.log(h + eps)) + (1-y).dot(np.log(1-h + eps)))
    if reg_lambda != 0.0:
        cost += (reg_lambda/(2*m)) * np.sum(theta[1:]**2)
    grad = (1.0/m) * X.T.dot(h - y)
    if reg_lambda != 0.0:
        reg = (reg_lambda/m) * theta
        reg[0] = 0.0
        grad += reg
    return cost, grad

def gradient_descent_logistic(X, y, alpha=0.1, num_iters=1000, reg_lambda=0.0, theta_init=None, tol=None):
    m, n = X.shape
    if theta_init is None:
        theta = np.zeros(n)
    else:
        theta = theta_init.reshape(-1)
    J_history = []
    for i in range(num_iters):
        cost, grad = cost_and_grad(theta, X, y, reg_lambda=reg_lambda)
        theta = theta - alpha * grad
        J_history.append(cost)
        if tol is not None and i > 0 and abs(J_history[-2] - J_history[-1]) < tol:
            break
    return theta, np.array(J_history)

def predict_proba(X, theta):
    return sigmoid(X.dot(theta.reshape(-1)))

def predict(X, theta, threshold=0.5):
    return (predict_proba(X, theta) >= threshold).astype(int)

def evaluate_classifier(y_true, y_pred, y_score=None):
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc_val = None
    if y_score is not None:
        try:
            auc_val = roc_auc_score(y_true, y_score)
        except Exception:
            auc_val = None
    return {"confusion_matrix": cm, "precision": prec, "recall": rec, "f1": f1, "auc": auc_val}

def plot_roc(y_true, y_score, title="ROC Curve", savepath=None):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc_val = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, lw=2, label=f"AUC = {auc_val:.3f}")
    plt.plot([0,1], [0,1], '--', color='gray')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    if savepath:
        plt.savefig(savepath, dpi=150, bbox_inches='tight')
    plt.close()
    return auc_val

def plot_decision_boundary_2d(X, y, clf_func, title="Decision Boundary", grid_step=0.02, savepath=None):
    x_min, x_max = X[:,0].min() - 1, X[:,0].max() + 1
    y_min, y_max = X[:,1].min() - 1, X[:,1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, grid_step), np.arange(y_min, y_max, grid_step))
    grid = np.c_[xx.ravel(), yy.ravel()]
    probs = clf_func(grid)
    probs = np.array(probs).reshape(-1)
    Z = (probs >= 0.5).astype(int).reshape(xx.shape)
    plt.figure(figsize=(8,6))
    plt.contourf(xx, yy, Z, alpha=0.2, cmap=plt.cm.Paired)
    plt.scatter(X[:,0], X[:,1], c=y, edgecolor='k', cmap=plt.cm.Paired)
    plt.title(title)
    if savepath:
        plt.savefig(savepath, dpi=150, bbox_inches='tight')
    plt.close()

def main():
    img_dir = os.path.join(os.getcwd(), "img")
    data_dir = os.path.join(os.getcwd(), "data")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)
    X, y, feature_names = load_pima_from_openml_or_local()
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1764706, random_state=42, stratify=y_temp)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)
    def add_bias(X): return np.hstack([np.ones((X.shape[0],1)), X])
    X_train_b = add_bias(X_train_s)
    X_val_b = add_bias(X_val_s)
    X_test_b = add_bias(X_test_s)
    theta_reg, _ = gradient_descent_logistic(X_train_b, y_train, alpha=1.0, num_iters=2000, reg_lambda=1.0, tol=1e-8)
    val_probs_reg = predict_proba(X_val_b, theta_reg)
    val_preds_reg = (val_probs_reg >= 0.5).astype(int)
    sk_reg = LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', max_iter=1000)
    sk_reg.fit(X_train_s, y_train)
    test_probs_scratch = predict_proba(X_test_b, theta_reg)
    test_preds_scratch = (test_probs_scratch >= 0.5).astype(int)
    test_metrics_scratch = evaluate_classifier(y_test, test_preds_scratch, y_score=test_probs_scratch)
    test_probs_sk = sk_reg.predict_proba(X_test_s)[:,1]
    test_preds_sk = sk_reg.predict(X_test_s)
    test_metrics_sk = evaluate_classifier(y_test, test_preds_sk, y_score=test_probs_sk)
    roc_scratch_path = os.path.join(img_dir, "roc_scratch.png")
    roc_sk_path = os.path.join(img_dir, "roc_sklearn.png")
    plot_roc(y_test, test_probs_scratch, title="ROC (scratch L2) - Test", savepath=roc_scratch_path)
    plot_roc(y_test, test_probs_sk, title="ROC (sklearn L2) - Test", savepath=roc_sk_path)
    regs = [0.0, 0.01, 0.1, 1.0, 10.0, 100.0]
    sweep_results = []
    for rl in regs:
        th, _ = gradient_descent_logistic(X_train_b, y_train, alpha=1.0, num_iters=1500, reg_lambda=rl, tol=1e-8)
        val_probs = predict_proba(X_val_b, th)
        val_preds = (val_probs >= 0.5).astype(int)
        metrics = evaluate_classifier(y_val, val_preds, y_score=val_probs)
        sweep_results.append({"reg_lambda": rl, "val_precision": metrics["precision"], "val_recall": metrics["recall"], "val_f1": metrics["f1"], "val_auc": metrics["auc"]})
    df_sweep = pd.DataFrame(sweep_results)
    df_sweep.to_csv(os.path.join(data_dir, "reg_sweep_validation.csv"), index=False)
    X_lin, y_lin = make_classification(n_samples=300, n_features=2, n_redundant=0, n_informative=2, class_sep=2.0, random_state=42)
    X_nlin, y_nlin = make_moons(n_samples=300, noise=0.25, random_state=42)
    sc2 = StandardScaler()
    X_lin_s = sc2.fit_transform(X_lin)
    X_nlin_s = sc2.fit_transform(X_nlin)
    X_lin_b = add_bias(X_lin_s)
    th_lin, _ = gradient_descent_logistic(X_lin_b, y_lin, alpha=1.0, num_iters=1500, reg_lambda=1.0)
    db_lin_path = os.path.join(img_dir, "db_lin_scratch.png")
    plot_decision_boundary_2d(X_lin_s, y_lin, lambda pts: predict_proba(add_bias(sc2.transform(pts)), th_lin), title="Decision boundary (linearly separable) - scratch", savepath=db_lin_path)
    sk_lin = LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', max_iter=1000)
    sk_lin.fit(X_nlin_s, y_nlin)
    db_moons_path = os.path.join(img_dir, "db_moons_sklearn.png")
    plot_decision_boundary_2d(X_nlin_s, y_nlin, lambda pts: sk_lin.predict_proba(pts)[:,1], title="Decision boundary (moons) - sklearn", savepath=db_moons_path)
    df_test = pd.DataFrame([
        {"model": "scratch_L2", "precision": test_metrics_scratch["precision"], "recall": test_metrics_scratch["recall"], "f1": test_metrics_scratch["f1"], "auc": test_metrics_scratch["auc"]},
        {"model": "sklearn_L2", "precision": test_metrics_sk["precision"], "recall": test_metrics_sk["recall"], "f1": test_metrics_sk["f1"], "auc": test_metrics_sk["auc"]}
    ])
    df_test.to_csv(os.path.join(data_dir, "test_metrics_comparison.csv"), index=False)

if __name__ == "__main__":
    main()
