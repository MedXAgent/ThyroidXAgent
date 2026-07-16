import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import Any, Dict, List, Tuple, Set, Optional
from dataclasses import dataclass, asdict

# ===================== 1. 医疗本体定义 (Ontology) =====================
# 用于解决同义词和语义提取问题
# 列表顺序关键：长词在前，短词在后，用于最大匹配

MORPH_RULES = {
    # ---------------- 回声水平 (Echogenicity) ----------------
    "ECHO_AN":      ["细小无回声区", "小片状无回声", "不规则液性暗区", "蜂窝状液性暗区", "液性暗区", "无回声"],
    "ECHO_HYPER":   ["点状强回声", "强回声", "高回声"],
    "ECHO_ISO":     ["等回声"],
    "ECHO_HYPO":    ["极低回声", "见低回声", "低回声", "弱回声"],
    "ECHO_MIXED":   ["混合性回声", "混合回声", "囊实混合", "囊实性"],

    # ---------------- 回声质地 (Texture) ----------------
    "TEXTURE_HOMO": ["内部回声均匀", "实质回声均匀", "腺实质回声均匀", "回声均匀"],
    "TEXTURE_HETERO": ["内部回声不均匀", "内部回声欠均匀", "内部回声尚均匀",
                       "实质回声欠均匀", "实质回声不均匀", "回声欠均匀", "回声不均匀"],

    # ---------------- 边界/边缘 (Margin) ----------------
    "MARGIN_CLEAR": ["边界清晰", "边界清楚", "边界清", "边界可见",
                     "边缘光整", "边缘尚光整", "包膜完整", "包膜光滑", "腺包膜光滑"],
    "MARGIN_ILL":   ["边界模糊", "边界不清", "边界欠清", "边缘欠光整", "边缘不光整", "毛刺"],

    # ---------------- 形态 (Shape) ----------------
    "SHAPE_REG":    ["形态规则", "形态尚规则", "形态规整", "椭圆形", "圆形"],
    "SHAPE_IRREG":  ["形态不规则", "形态欠规则", "分叶状"],
    "SHAPE_TALL":   ["纵横比大于1", "纵横比>1", "直立状"],
    "SHAPE_WIDE":   ["纵横比小于1", "纵横比<1"],

    # ---------------- 钙化 (Calcification) ----------------
    "CALC_MICRO":   ["多发点状强回声", "点状强回声", "微钙化", "细沙样钙化"],
    "CALC_MACRO":   ["粗大钙化灶", "粗大钙化", "弧形钙化", "环状钙化"],
    "CALC_ANY":     ["伴钙化", "可见钙化"],

    # ---------------- 后方回声 (Posterior) ----------------
    "POST_ENHANCE": ["后壁回声增强", "后方回声增强"],
    "POST_SHADOW":  ["后方伴声影", "后方声影", "伴声影"],
    "ARTIFACT_COMET": ["彗星尾征", "彗尾"],

    # ---------------- 成分 (Composition) ----------------
    "COMP_SOLID":   ["实性为主", "实性"],
    "COMP_CYSTIC":  ["囊性为主", "囊性"],
}

# ===================== 2. 通用工具函数 =====================

def safe_get(d: Dict, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

def is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)

def is_present(value: Any, allow_unspecified: bool = False) -> bool:
    """判断字段是否有效存在"""
    if value is None:
        return False
    if isinstance(value, str):
        text = value.strip()
        if text == "":
            return False
        if not allow_unspecified and text.lower() in ["unspecified", "unknown", "null"]:
            return False
    return True

def mre(p: float, g: float, eps: float = 1e-6) -> float:
    """相对误差"""
    return abs(p - g) / max(abs(g), eps)

def score_from_mre_smooth(
    mre_value: Optional[float],
    tau: float = 0.2,
    p: float = 2.0,
    floor: float = 0.0
) -> Optional[float]:
    """平滑 MRE 评分"""
    if mre_value is None:
        return None
    if mre_value < 0:
        mre_value = 0.0
    ratio = mre_value / max(tau, 1e-6)
    score = max(floor, min(1.0, 2 ** (-(ratio ** p))))
    return score

def vascular_grade_to_int(desc: Any) -> Optional[int]:
    """将血流描述转为 0-3 整数"""
    if is_number(desc):
        return int(desc)
    if not isinstance(desc, str):
        return None
    text = desc.strip()
    if any(x in text for x in ["未见", "无血流", "未探及"]):
        return 0
    if "少量" in text:
        return 1
    if any(x in text for x in ["稍丰富", "稍多"]):
        return 2
    if any(x in text for x in ["丰富", "明显", "较丰富"]):
        return 3
    return None

def vascular_grade_diff_score(gt: Optional[int], pd: Optional[int]) -> Optional[float]:
    if gt is None or pd is None:
        return None
    return max(0.0, 1.0 - abs(gt - pd) / 3.0)

def compute_max_diameter(size_mm: Dict[str, Any]) -> float:
    """计算病灶最大径"""
    if not isinstance(size_mm, dict):
        return 0.0
    candidates = []
    for k in ["ap", "transverse", "longitudinal", "max_diameter_mm"]:
        v = size_mm.get(k, None)
        if is_number(v):
            candidates.append(float(v))
    if not candidates:
        return 0.0
    return max(candidates)

# ===================== 3. 核心算法类 =====================

class MorphologyExtractor:
    """
    基于本体的概念提取器，支持最大匹配优先策略。
    用于替代原本简单的 MORPH_TOKENS 列表匹配。
    """
    def __init__(self, ontology: Dict[str, List[str]]):
        self.ontology = ontology
        # 预处理：生成 [(keyword, concept_id), ...] 并按 keyword 长度降序排列
        self.patterns = []
        for concept_id, keywords in ontology.items():
            for kw in keywords:
                self.patterns.append((kw, concept_id))
        # 确保长词优先匹配
        self.patterns.sort(key=lambda x: len(x[0]), reverse=True)

    def extract(self, text: str) -> Set[str]:
        if not text or not isinstance(text, str):
            return set()
        detected_concepts = set()
        temp_text = text
        for keyword, concept_id in self.patterns:
            if keyword in temp_text:
                detected_concepts.add(concept_id)
                # 掩盖已匹配的词，防止子串误匹配
                mask = "#" * len(keyword)
                temp_text = temp_text.replace(keyword, mask)
        return detected_concepts

    def compute_f1(self, gt_text: str, pd_text: str) -> Tuple[float, float, float]:
        """计算两个文本在形态学概念层面的 F1 分数"""
        gt_concepts = self.extract(gt_text)
        pd_concepts = self.extract(pd_text)
        if not gt_concepts and not pd_concepts:
            return 1.0, 1.0, 1.0 # 均无描述，视为一致
        if not gt_concepts or not pd_concepts:
            return 0.0, 0.0, 0.0
        intersection = gt_concepts & pd_concepts
        precision = len(intersection) / len(pd_concepts)
        recall = len(intersection) / len(gt_concepts)
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)
        return precision, recall, f1

@dataclass
class MatchMetrics:
    precision: float
    recall: float
    f1: float
    hallucination_rate: float
    matched_pairs: List[Tuple[dict, dict]]
    missed_gt: List[dict]
    extra_pred: List[dict]

class LesionMatcher:
    """
    基于二分图匹配（匈牙利算法）的病灶匹配器。
    """
    def __init__(self, match_threshold=0.5, w_size=0.7, w_feat=0.3):
        self.match_threshold = match_threshold
        self.w_size = w_size
        self.w_feat = w_feat

    def _get_lobe_normalized(self, lesion: dict) -> str:
        lobe = safe_get(lesion, "location", "lobe")
        return lobe.lower() if lobe else "unknown"

    def _compute_similarity(self, g: dict, p: dict) -> float:
        # 1. 位置硬约束
        g_loc = self._get_lobe_normalized(g)
        p_loc = self._get_lobe_normalized(p)

        # 互斥逻辑：如果明确是左右互斥，则得分为0
        mask_loc = 1.0
        if g_loc in ["left", "right"] and p_loc in ["left", "right"] and g_loc != p_loc:
            mask_loc = 0.0
        if mask_loc == 0.0:
            return 0.0

        # 2. 尺寸相似度 (IoU-like ratio on max diameter)
        g_d = compute_max_diameter(g.get("size_mm", {}))
        p_d = compute_max_diameter(p.get("size_mm", {}))
        s_size = 0.0
        if g_d > 0 and p_d > 0:
            s_size = min(g_d, p_d) / max(g_d, p_d)
        elif g_d == 0 and p_d == 0:
            s_size = 0.5

        # 3. 特征一致性（目前只看 composition）
        s_feat = 0.5
        g_comp = g.get("composition")
        p_comp = p.get("composition")
        if is_present(g_comp) and is_present(p_comp):
            s_feat = 1.0 if g_comp == p_comp else 0.0

        return mask_loc * (self.w_size * s_size + self.w_feat * s_feat)

    def match(self, gt_lesions: List[dict], pred_lesions: List[dict]) -> MatchMetrics:
        m = len(gt_lesions)
        n = len(pred_lesions)

        if m == 0 and n == 0:
            return MatchMetrics(1.0, 1.0, 1.0, 0.0, [], [], [])
        if m == 0: # 全是幻觉
            return MatchMetrics(0.0, 0.0, 0.0, 1.0, [], [], pred_lesions)
        if n == 0: # 全是漏诊
            return MatchMetrics(0.0, 0.0, 0.0, 0.0, [], gt_lesions, [])

        # 构建 Cost Matrix (1 - Similarity)
        cost_matrix = np.ones((m, n))
        for i in range(m):
            for j in range(n):
                sim = self._compute_similarity(gt_lesions[i], pred_lesions[j])
                cost_matrix[i, j] = 1.0 - sim

        # 匈牙利算法求解
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matched_pairs = []
        matched_gt_indices = set()
        matched_pred_indices = set()
        for r, c in zip(row_ind, col_ind):
            similarity = 1.0 - cost_matrix[r, c]
            if similarity >= self.match_threshold:
                matched_pairs.append((gt_lesions[r], pred_lesions[c]))
                matched_gt_indices.add(r)
                matched_pred_indices.add(c)

        tp = len(matched_pairs)
        fn_list = [gt_lesions[i] for i in range(m) if i not in matched_gt_indices]
        fp_list = [pred_lesions[j] for j in range(n) if j not in matched_pred_indices]

        precision = tp / n if n > 0 else 0.0
        recall = tp / m if m > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        hallucination_rate = len(fp_list) / n if n > 0 else 0.0

        return MatchMetrics(precision, recall, f1, hallucination_rate,
                            matched_pairs, fn_list, fp_list)

# ===================== 4. 评估主类 =====================

@dataclass
class ReportScores:
    # 尺寸
    thyroid_size_mre: Optional[float]
    thyroid_size_score: Optional[float]
    lesion_size_mre: Optional[float]
    lesion_size_score: Optional[float]

    # 血流
    parenchyma_vascular_score: Optional[float]
    lesion_vascular_score: Optional[float]

    # 病灶检测
    lesion_detection_precision: Optional[float]
    lesion_detection_recall: Optional[float]
    lesion_detection_f1: Optional[float]
    lesion_hallucination_rate: Optional[float]

    # 特征与形态
    lesion_feature_accuracy: Optional[float]
    lesion_morph_f1: Optional[float]
    parenchyma_morph_f1: Optional[float]

    # 综合评分
    overall_score: Optional[float]
    completeness_pd: Optional[float]
    completeness_gd: Optional[float]
    final_score: Optional[float]

class ReportEvaluator:
    def __init__(
        self,
        size_mre_tau=0.2,
        weights=None,
        fusion_alpha=0.3,
        gate_min=0.5,
        match_threshold=0.5
    ):
        self.size_mre_tau = size_mre_tau
        self.fusion_alpha = fusion_alpha
        self.gate_min = gate_min

        self.morph_extractor = MorphologyExtractor(MORPH_RULES)
        self.matcher = LesionMatcher(match_threshold=match_threshold)

        self.weights = weights or {
            "thyroid_size": 0.2,
            "lesion_size": 0.15,
            "vascular": 0.15,
            "lesion_detection": 0.15,
            "lesion_feature": 0.2,
            "morphology": 0.15,
        }

        self.completeness_weights = {
            "thyroid_size": 0.25,
            "parenchyma": 0.25,
            "lesions": 0.35,
            "impression": 0.10,
            "lymph_nodes": 0.05
        }

    # ---------- 用于判断“GT 是否有这一类信息” ----------

    def _has_thyroid_size(self, report: Dict) -> bool:
        """判断 report 中是否存在任何甲状腺体积相关信息"""
        for lobe in ["left_lobe", "right_lobe"]:
            for dim in ["length_mm", "width_mm", "thickness_mm"]:
                v = safe_get(report, "findings", "thyroid_measurements", lobe, dim)
                if is_number(v):
                    return True
        v = safe_get(report, "findings", "thyroid_measurements", "isthmus", "thickness_mm")
        if is_number(v):
            return True
        return False

    def _has_lesion_size(self, report: Dict) -> bool:
        """判断 report 中是否存在任何病灶尺寸信息"""
        lesions = safe_get(report, "findings", "lesions", default=[]) or []
        for lesion in lesions:
            size_mm = lesion.get("size_mm", {}) or {}
            for v in size_mm.values():
                if is_number(v):
                    return True
        return False

    def _apply_null_policy(self, score: Optional[float], gt_has: bool, pd_has: bool) -> Optional[float]:
        """
        统一的 null 处理策略：
        - 如果 score 为 None 且 GT 有而 PD 没有 -> 记为 0 分 (会进入 overall_score 加权)
        - 其它情况保持 None （不参与 overall_score 的权重计算）
        """
        if score is None:
            if gt_has and not pd_has:
                return 0.0
            else:
                return None
        return score

    # ----------------------------------------------------

    def evaluate(self, gd: Dict, pd: Dict) -> ReportScores:
        # 1. 匹配病灶
        gt_lesions = safe_get(gd, "findings", "lesions", default=[]) or []
        pd_lesions = safe_get(pd, "findings", "lesions", default=[]) or []
        match_res = self.matcher.match(gt_lesions, pd_lesions)

        # 2. 各子项评估
        # (A) 尺寸
        thyroid_score, t_mre = self._eval_thyroid_size(gd, pd)
        lesion_score, l_mre = self._eval_lesion_size(match_res)

        # 应用 null 处理策略：GD 有而 PD 没有 -> 记为 0 分并参与 overall_score
        gt_has_thyroid = self._has_thyroid_size(gd)
        pd_has_thyroid = self._has_thyroid_size(pd)
        thyroid_score = self._apply_null_policy(thyroid_score, gt_has_thyroid, pd_has_thyroid)

        gt_has_lesion_size = self._has_lesion_size(gd)
        pd_has_lesion_size = self._has_lesion_size(pd)
        lesion_score = self._apply_null_policy(lesion_score, gt_has_lesion_size, pd_has_lesion_size)

        # (B) 血流
        par_vasc = self._eval_parenchyma_vascular(gd, pd)
        les_vasc = self._eval_lesion_vascular(match_res)
        vasc_score = self._merge_scores([par_vasc, les_vasc], [0.4, 0.6])

        # (C) 形态（文本概念 F1）
        par_morph = self._eval_text_morph(
            safe_get(gd, "findings", "parenchyma", "description"),
            safe_get(pd, "findings", "parenchyma", "description")
        )
        les_morph = self._eval_lesion_morph(match_res)
        morph_score = self._merge_scores([par_morph, les_morph], [0.3, 0.7])

        # (D) 病灶特征
        feat_score = self._eval_lesion_features(match_res)

        # 3. 汇总 overall_score
        components = [
            (thyroid_score, self.weights["thyroid_size"]),
            (lesion_score, self.weights["lesion_size"]),
            (vasc_score, self.weights["vascular"]),
            (match_res.f1, self.weights["lesion_detection"]),
            (feat_score, self.weights["lesion_feature"]),
            (morph_score, self.weights["morphology"])
        ]
        valid_weights = sum(w for v, w in components if v is not None)
        overall_score = None
        if valid_weights > 0:
            overall_score = sum(v * w for v, w in components if v is not None) / valid_weights

        # 4. 完整性 + 融合
        comp_pd = self.evaluate_completeness(pd)
        comp_gd = self.evaluate_completeness(gd)

        final = overall_score
        if overall_score is not None and comp_pd is not None:
            final = self.fusion_alpha * comp_pd + (1 - self.fusion_alpha) * overall_score
        elif overall_score is not None:
            final = overall_score
        elif comp_pd is not None:
            final = comp_pd

        # 5. 闸门：病灶检测 F1 过低时整体打折
        if final is not None and gt_lesions:
            gate = self.gate_min + (1.0 - self.gate_min) * max(match_res.f1, 0.0)
            final *= gate

        return ReportScores(
            thyroid_size_mre=t_mre, thyroid_size_score=thyroid_score,
            lesion_size_mre=l_mre, lesion_size_score=lesion_score,
            parenchyma_vascular_score=par_vasc, lesion_vascular_score=les_vasc,
            lesion_detection_precision=match_res.precision,
            lesion_detection_recall=match_res.recall,
            lesion_detection_f1=match_res.f1,
            lesion_hallucination_rate=match_res.hallucination_rate,
            lesion_feature_accuracy=feat_score,
            lesion_morph_f1=les_morph, parenchyma_morph_f1=par_morph,
            overall_score=overall_score, completeness_pd=comp_pd,
            completeness_gd=comp_gd, final_score=final
        )

    # --- 内部评估逻辑实现 ---

    def _eval_thyroid_size(self, gd, pd):
        """甲状腺器官尺寸 MRE"""
        pairs = []
        for lobe in ["left_lobe", "right_lobe"]:
            for dim in ["length_mm", "width_mm", "thickness_mm"]:
                g = safe_get(gd, "findings", "thyroid_measurements", lobe, dim)
                p = safe_get(pd, "findings", "thyroid_measurements", lobe, dim)
                if is_number(g) and is_number(p):
                    pairs.append((g, p))

        g_ist = safe_get(gd, "findings", "thyroid_measurements", "isthmus", "thickness_mm")
        p_ist = safe_get(pd, "findings", "thyroid_measurements", "isthmus", "thickness_mm")
        if is_number(g_ist) and is_number(p_ist):
            pairs.append((g_ist, p_ist))

        if not pairs:
            return None, None
        mres = [mre(p, g) for g, p in pairs]
        avg_mre = sum(mres) / len(mres)
        score = score_from_mre_smooth(avg_mre, tau=self.size_mre_tau)
        return score, avg_mre

    def _eval_lesion_size(self, match_res: MatchMetrics):
        """
        病灶尺寸 MRE (基于匹配对) —— 修改版：
        对所有匹配病灶的 ap / transverse / longitudinal / max_diameter_mm
        只要双方都有数值的维度，分别计算 MRE，最后整体平均。
        """
        mres = []
        for g, p in match_res.matched_pairs:
            g_size = g.get("size_mm", {}) or {}
            p_size = p.get("size_mm", {}) or {}
            for k in ["ap", "transverse", "longitudinal", "max_diameter_mm"]:
                gv = g_size.get(k)
                pv = p_size.get(k)
                if is_number(gv) and is_number(pv):
                    mres.append(mre(pv, gv))

        if not mres:
            return None, None
        avg_mre = sum(mres) / len(mres)
        score = score_from_mre_smooth(avg_mre, tau=0.3)
        return score, avg_mre

    def _eval_parenchyma_vascular(self, gd, pd):
        g = safe_get(gd, "findings", "parenchyma", "vascularity", "grade")
        p = safe_get(pd, "findings", "parenchyma", "vascularity", "grade")
        if g is None:
            g = safe_get(gd, "findings", "parenchyma", "vascularity", "description")
        if p is None:
            p = safe_get(pd, "findings", "parenchyma", "vascularity", "description")
        return vascular_grade_diff_score(vascular_grade_to_int(g), vascular_grade_to_int(p))

    def _eval_lesion_vascular(self, match_res: MatchMetrics):
        scores = []
        for g, p in match_res.matched_pairs:
            gv = g.get("vascularity", {}).get("grade")
            pv = p.get("vascularity", {}).get("grade")

            # 只有在 grade 为 None 的时候才回落到 description
            if gv is None:
                gv = g.get("vascularity", {}).get("description")
            if pv is None:
                pv = p.get("vascularity", {}).get("description")

            s = vascular_grade_diff_score(vascular_grade_to_int(gv), vascular_grade_to_int(pv))
            if s is not None:
                scores.append(s)

        return sum(scores) / len(scores) if scores else None

    def _eval_text_morph(self, t1, t2):
        """使用 MorphologyExtractor 计算 Concept F1"""
        _, _, f1 = self.morph_extractor.compute_f1(t1 or "", t2 or "")
        return f1

    def _eval_lesion_morph(self, match_res: MatchMetrics):
        scores = []
        for g, p in match_res.matched_pairs:
            s = self._eval_text_morph(g.get("morphology_text"), p.get("morphology_text"))
            scores.append(s)
        return sum(scores) / len(scores) if scores else None

    def _eval_lesion_features(self, match_res: MatchMetrics):
        fields = ["composition", "echogenicity", "margin", "shape"]
        scores = []
        for g, p in match_res.matched_pairs:
            correct = 0
            total = 0
            for f in fields:
                gv = g.get(f)
                pv = p.get(f)
                if is_present(gv):
                    total += 1
                    # 简单比较，后续可以扩展为 Ontology
                    if gv == pv:
                        correct += 1

            # 钙化/echogenic_foci 集合比较
            g_foci = set(g.get("echogenic_foci", []) or [])
            p_foci = set(p.get("echogenic_foci", []) or [])
            if g_foci:
                total += 1
                if g_foci == p_foci:
                    correct += 1

            if total > 0:
                scores.append(correct / total)
        return sum(scores) / len(scores) if scores else None

    def evaluate_completeness(self, report: Dict) -> Optional[float]:
        """完整性检查逻辑"""
        findings = report.get("findings", {}) or {}

        # 1) 甲状腺尺寸完整性
        measure_fields = [
            ("left_lobe", "length_mm"),
            ("left_lobe", "width_mm"),
            ("left_lobe", "thickness_mm"),
            ("right_lobe", "length_mm"),
            ("right_lobe", "width_mm"),
            ("right_lobe", "thickness_mm"),
            ("isthmus", "thickness_mm"),
        ]
        m_total = 0
        m_filled = 0
        for lobe, dim in measure_fields:
            v = safe_get(report, "findings", "thyroid_measurements", lobe, dim)
            m_total += 1
            if is_number(v):
                m_filled += 1
        thyroid_size_comp = (m_filled / m_total) if m_total > 0 else None

        # 2) 实质完整性
        par = findings.get("parenchyma", {}) or {}
        par_checks = []
        size_present = is_present(par.get("size"))
        echo_present = is_present(par.get("echo_pattern"))
        vas_desc = safe_get(report, "findings", "parenchyma", "vascularity", "description")
        vas_grade = safe_get(report, "findings", "parenchyma", "vascularity", "grade")
        vas_present = is_present(vas_desc, allow_unspecified=True) or is_number(vas_grade)
        par_checks.append(size_present)
        par_checks.append(echo_present)
        par_checks.append(vas_present)
        parenchyma_comp = sum(1.0 for c in par_checks if c) / len(par_checks) if par_checks else None

        # 3) 病灶完整性
        lesions = findings.get("lesions", []) or []
        if not lesions:
            lesions_comp = 1.0
        else:
            per_lesion_scores = []
            for lesion in lesions:
                lt = 0
                lg = 0

                lt += 1  # lobe
                if is_present(safe_get(lesion, "location", "lobe")):
                    lg += 1

                lt += 1  # size
                size_mm = lesion.get("size_mm", {}) or {}
                if any(is_number(v) for v in size_mm.values()):
                    lg += 1

                lt += 1  # comp
                if is_present(lesion.get("composition")):
                    lg += 1

                lt += 1  # echo
                if is_present(lesion.get("echogenicity")):
                    lg += 1

                lt += 1  # margin
                if is_present(lesion.get("margin")):
                    lg += 1

                lt += 1  # vascularity
                vdesc = safe_get(lesion, "vascularity", "description")
                vgrade = safe_get(lesion, "vascularity", "grade")
                if is_present(vdesc, allow_unspecified=True) or is_number(vgrade):
                    lg += 1

                lt += 1  # morph text
                if is_present(lesion.get("morphology_text"), allow_unspecified=True):
                    lg += 1

                if lt > 0:
                    per_lesion_scores.append(lg / lt)
            lesions_comp = sum(per_lesion_scores) / len(per_lesion_scores) if per_lesion_scores else None

        # 4) 淋巴结完整性
        ln = findings.get("lymph_nodes", None)
        lymph_comp = None
        if isinstance(ln, dict):
            described = ln.get("described", None)
            desc = ln.get("description", None)
            if described is True and is_present(desc, allow_unspecified=True):
                lymph_comp = 1.0
            elif described is False:
                lymph_comp = 0.0

        # 5) Impression 完整性
        impression = report.get("impression", {}) or {}
        diagnoses = impression.get("diagnoses", []) or []
        lesions_exist = bool(lesions)

        imp_total = 0
        imp_filled = 0

        imp_total += 1
        if any(is_present(d.get("text"), allow_unspecified=True) for d in diagnoses):
            imp_filled += 1

        if lesions_exist:
            imp_total += 1
            if any(is_present(d.get("ti_rads_category"), allow_unspecified=True) for d in diagnoses):
                imp_filled += 1

        impression_comp = (imp_filled / imp_total) if imp_total > 0 else None

        # 汇总完整性
        comps = []
        total_w = 0.0

        def add_comp(v, key):
            nonlocal total_w
            if v is None:
                return
            w = self.completeness_weights[key]
            comps.append((v, w))
            total_w += w

        add_comp(thyroid_size_comp, "thyroid_size")
        add_comp(parenchyma_comp, "parenchyma")
        add_comp(lesions_comp, "lesions")
        add_comp(impression_comp, "impression")
        add_comp(lymph_comp, "lymph_nodes")

        if total_w == 0 or not comps:
            return None
        return sum(v * w for v, w in comps) / total_w

    def _merge_scores(self, scores, weights):
        valid = [(s, w) for s, w in zip(scores, weights) if s is not None]
        if not valid:
            return None
        return sum(s * w for s, w in valid) / sum(w for s, w in valid)

# ===================== 5. 运行入口 =====================

if __name__ == "__main__":
    try:
        with open("gd.json", "r", encoding="utf-8") as f:
            gd = json.load(f)
        with open("pd.json", "r", encoding="utf-8") as f:
            pd = json.load(f)

        evaluator = ReportEvaluator()
        scores = evaluator.evaluate(gd, pd)
        print(json.dumps(asdict(scores), ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"Error: {e}")
