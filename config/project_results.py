"""Actual project results from the user's final Phase 5 and Phase 6 summaries."""
PROJECT_KPIS = {
    "all_shots": 100864, "non_penalty_shots": 99746, "penalties_excluded": 1118,
    "non_penalty_goals": 10233, "non_penalty_goal_rate": 0.1025905800733864,
    "competitions": 24, "matches": 3961, "test_shots": 19863,
    "test_goals": 1734, "test_goal_rate": 0.08729799123999396, "model_features": 60,
}
MODEL_CONFIGS = {
    "Decision Tree": "max_depth=8; min_samples_leaf=50",
    "KNN": "n_neighbors=51; distance weighting",
    "SVM": "C=0.1; linear kernel; sigmoid probability calibration",
    "Random Forest": "250 trees; max_depth=20; min_samples_leaf=20",
}
VALIDATION_THRESHOLDS = {
    "Decision Tree": 0.22764227642276422, "KNN": 0.18000410626977914,
    "SVM": 0.19021962808651627, "Random Forest": 0.24940678824067736,
    "StatsBomb xG (benchmark)": 0.18119287,
}
VALIDATION_METRICS = [
 {"model":"Random Forest","brier_score":0.0750397778406336,"log_loss":0.26253379804706045,"roc_auc":0.8158757196249458,"pr_auc":0.43577900991648477,"accuracy":0.8802678219771564,"precision":0.42916419679905154,"recall":0.45678233438485805,"f1":0.44254278728606355},
 {"model":"SVM","brier_score":0.07598737864990833,"log_loss":0.26681976879083397,"roc_auc":0.810161431269274,"pr_auc":0.41940621774210035,"accuracy":0.8742286989628463,"precision":0.40841173215273935,"recall":0.465615141955836,"f1":0.43514150943396224},
 {"model":"StatsBomb xG (benchmark)","brier_score":0.07561494770148851,"log_loss":0.2680311914011218,"roc_auc":0.8061222173866518,"pr_auc":0.42430323598128517,"accuracy":0.8641197321780228,"precision":0.38358137301968315,"recall":0.5041009463722398,"f1":0.435659760087241},
 {"model":"Decision Tree","brier_score":0.07811922862087466,"log_loss":0.2736029915518674,"roc_auc":0.7988068133624145,"pr_auc":0.3760407713292616,"accuracy":0.8567677563345149,"precision":0.356144578313253,"recall":0.4662460567823344,"f1":0.40382513661202185},
 {"model":"KNN","brier_score":0.07902350692086386,"log_loss":0.29644233492263006,"roc_auc":0.7838278442418333,"pr_auc":0.3730798035279238,"accuracy":0.8383221740842851,"precision":0.3267561168113654,"recall":0.522397476340694,"f1":0.40203932993445013},
]
TEST_METRICS = [
 {"model":"Random Forest","threshold":0.24940678824067736,"accuracy":0.892161304938831,"precision":0.39171974522292996,"recall":0.42560553633217996,"f1":0.4079601990049751,"roc_auc":0.8168031071439001,"pr_auc":0.386495128181356,"brier_score":0.06571949884163426,"log_loss":0.235262815336498,"mean_predicted_xg":0.09667324139360037,"observed_goal_rate":0.08729799123999396,"true_positives":738,"false_positives":1146,"true_negatives":16983,"false_negatives":996},
 {"model":"StatsBomb xG (benchmark)","threshold":0.18119287,"accuracy":0.8777626743190857,"precision":0.3513281919451585,"recall":0.4728950403690888,"f1":0.4031465093411996,"roc_auc":0.8124197130611369,"pr_auc":0.39222694385446066,"brier_score":0.06549242682618653,"log_loss":0.23634890180944007,"mean_predicted_xg":0.08906806302695967,"observed_goal_rate":0.08729799123999396,"true_positives":820,"false_positives":1514,"true_negatives":16615,"false_negatives":914},
 {"model":"SVM","threshold":0.19021962808651627,"accuracy":0.8855157831143332,"precision":0.3708133971291866,"recall":0.4469434832756632,"f1":0.4053347280334728,"roc_auc":0.8154688273702696,"pr_auc":0.37931830326877564,"brier_score":0.06655308629476138,"log_loss":0.23864872398013584,"mean_predicted_xg":0.09685834633721044,"observed_goal_rate":0.08729799123999396,"true_positives":775,"false_positives":1315,"true_negatives":16814,"false_negatives":959},
 {"model":"Decision Tree","threshold":0.22764227642276422,"accuracy":0.8767557770729497,"precision":0.33962264150943394,"recall":0.4359861591695502,"f1":0.38181818181818183,"roc_auc":0.7965086557996539,"pr_auc":0.33715812055119304,"brier_score":0.06816588687569596,"log_loss":0.24691613905088874,"mean_predicted_xg":0.0963582832181556,"observed_goal_rate":0.08729799123999396,"true_positives":756,"false_positives":1470,"true_negatives":16659,"false_negatives":978},
 {"model":"KNN","threshold":0.18000410626977914,"accuracy":0.8561143835271611,"precision":0.3016937191249118,"recall":0.4930795847750865,"f1":0.37434325744308233,"roc_auc":0.7824408858136578,"pr_auc":0.3383783183938881,"brier_score":0.0687304604184357,"log_loss":0.2624281514398791,"mean_predicted_xg":0.09585582786939968,"observed_goal_rate":0.08729799123999396,"true_positives":855,"false_positives":1979,"true_negatives":16150,"false_negatives":879},
]
THRESHOLD_SENSITIVITY = [
 {"threshold":0.249407,"validation_precision":0.42883,"validation_recall":0.45615,"validation_f1":0.442067,"test_accuracy":0.892161,"test_precision":0.39172,"test_recall":0.42561,"test_f1":0.40796,"test_fp":1146,"test_fn":996},
 {"threshold":0.30,"validation_precision":0.50387,"validation_recall":0.36972,"validation_f1":0.426492,"test_accuracy":0.90591,"test_precision":0.44882,"test_recall":0.34141,"test_f1":0.38782,"test_fp":727,"test_fn":1142},
 {"threshold":0.35,"validation_precision":0.56868,"validation_recall":0.27950,"validation_f1":0.37479,"test_accuracy":0.91376,"test_precision":0.51189,"test_recall":0.26067,"test_f1":0.34543,"test_fp":431,"test_fn":1282},
 {"threshold":0.40,"validation_precision":0.63636,"validation_recall":0.22082,"validation_f1":0.32787,"test_accuracy":0.91633,"test_precision":0.55882,"test_recall":0.19723,"test_f1":0.29156,"test_fp":270,"test_fn":1392},
 {"threshold":0.45,"validation_precision":0.68097,"validation_recall":0.16025,"validation_f1":0.25945,"test_accuracy":0.91809,"test_precision":0.63017,"test_recall":0.14937,"test_f1":0.24149,"test_fp":152,"test_fn":1475},
 {"threshold":0.50,"validation_precision":0.72388,"validation_recall":0.12240,"validation_f1":0.20939,"test_accuracy":0.91774,"test_precision":0.67241,"test_recall":0.11246,"test_f1":0.19269,"test_fp":95,"test_fn":1539},
]
SHAP_TOP15 = [
 {"feature":"gk_dist_to_shot","mean_abs_shap":0.017081006872971715},
 {"feature":"angle","mean_abs_shap":0.01703302345393355},
 {"feature":"distance","mean_abs_shap":0.015034158100750693},
 {"feature":"n_def_goal_side","mean_abs_shap":0.013367519015954324},
 {"feature":"goal_visible_frac_no_gk","mean_abs_shap":0.011836436028546598},
 {"feature":"dx","mean_abs_shap":0.008801072421468008},
 {"feature":"goal_visible_frac","mean_abs_shap":0.00793106258205215},
 {"feature":"dy_abs","mean_abs_shap":0.0075399264800348},
 {"feature":"gk_dist_to_goal_line","mean_abs_shap":0.005928841872793},
 {"feature":"nearest_def_dist","mean_abs_shap":0.005346771502716},
 {"feature":"gk_dist_to_goal_center","mean_abs_shap":0.004102243008472659},
 {"feature":"n_def_in_triangle","mean_abs_shap":0.004012128179149324},
 {"feature":"bp_head","mean_abs_shap":0.003502609956659104},
 {"feature":"kp_high","mean_abs_shap":0.003368584532194},
 {"feature":"gk_in_triangle","mean_abs_shap":0.002971722205557},
]
CALIBRATION_SUMMARY = [
 {"model":"Random Forest","brier_score":0.06571949884163426,"log_loss":0.235262815336498,"roc_auc":0.8168031071439001,"pr_auc":0.386495128181356,"mean_predicted_xg":0.09667324139360037,"observed_goal_rate":0.08729799123999396},
 {"model":"StatsBomb xG (benchmark)","brier_score":0.06549242682618653,"log_loss":0.23634890180944007,"roc_auc":0.8124197130611369,"pr_auc":0.39222694385446066,"mean_predicted_xg":0.08906806302695967,"observed_goal_rate":0.08729799123999396},
 {"model":"SVM","brier_score":0.06655308629476138,"log_loss":0.23864872398013584,"roc_auc":0.8154688273702696,"pr_auc":0.37931830326877564,"mean_predicted_xg":0.09685834633721044,"observed_goal_rate":0.08729799123999396},
 {"model":"Decision Tree","brier_score":0.06816588687569596,"log_loss":0.24691613905088874,"roc_auc":0.7965086557996539,"pr_auc":0.33715812055119304,"mean_predicted_xg":0.0963582832181556,"observed_goal_rate":0.08729799123999396},
 {"model":"KNN","brier_score":0.0687304604184357,"log_loss":0.2624281514398791,"roc_auc":0.7824408858136578,"pr_auc":0.3383783183936004,"mean_predicted_xg":0.09585582786939968,"observed_goal_rate":0.08729799123999396},
]
