import React from "react";

/**
 * DisclaimerBanner — fixed banner at the top of every page.
 *
 * Mirrors the disclaimer + watermark that the backend injects through
 * its DisclaimerMiddleware. Surfacing it here too gives the clinician
 * a constant reminder that any AI-generated content is informational
 * only and never replaces their clinical judgement.
 */
const DisclaimerBanner: React.FC = () => {
  return (
    <div className="mcc-disclaimer-banner" role="alert">
      <strong>免责声明：</strong>
      本输出为信息汇总参考，不构成诊断建议。
      任何经本系统返回的 LLM 摘要均带 <code>ai_summary=true</code> 水印且不可关闭；
      医师对差异点的最终采纳/修正/驳回决定将写入审计链。
    </div>
  );
};

export default DisclaimerBanner;