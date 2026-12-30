# AgentRecord — AI-Oceanography-Course

## 2026-07-31：排查点赞计数器不工作

### 现象
不同电脑显示固定点赞数，点击后不会真正增加（刷新后回到原值，且 24h 内无法再点）。

### 结论（已验证）
线上 JS 包中 Upstash 配置被编译为空字符串，远程写入从未生效，仅回退本机 `localStorage`。

### 相关历史
- 提交 `3c09045`：改用 Upstash Redis 直连（凭证经 `VITE_` 暴露在前端，且 Secrets 未配置）
- `api/like.mjs` 仍在仓库中，但前端一度不再调用

---

## 2026-07-31：方案 B — 恢复 Vercel Edge 代理

用户选择方案 B：前端只调自有 API，凭证留在服务端。

### 已做改动
- 重写 `src/lib/likesRemote.ts`：GET/POST 走 `VITE_LIKES_API_URL`，GET 失败时回退 GitHub raw
- `src/page.tsx`：远程失败时回滚乐观更新并 `clearLiked()`，避免卡死 24h
- 新增 `vercel.json`；`api/like.mjs` 改为 `export const config = { runtime: 'edge' }`
- CI 去掉 Upstash 环境变量；对 `public/likes.json` 做 `paths-ignore`
- 更新 `.env.example`、`README.md`

### 用户侧待完成（否则线上仍无法跨设备计数）
1. 在 Vercel 部署本仓库的 `api/like.mjs`，配置 `LIKES_GITHUB_PAT` / `LIKES_GH_OWNER` / `LIKES_GH_REPO`
2. 将接口完整 URL 写入 GitHub Secret `VITE_LIKES_API_URL`
3. 重新触发 GitHub Pages Deploy

### 2026-07-31：说明如何导入 Vercel
用户询问「Vercel 如何导入本仓库」。已将逐步操作写入 `README.md`「点赞计数器说明 → 部署 Vercel API」。
核心路径：vercel.com 用 GitHub 登录 → Add New Project → Import `scenty/AI-Oceanography-Course` → 配环境变量 → Deploy → 用 `/api/like` 作为 `VITE_LIKES_API_URL`。

### 2026-07-31：排查 https://ai-oceanography-course.vercel.app/api/like
用户反馈接口似乎未成功。本机探测结果：
- `*.vercel.app` DNS 被污染（解析到 Facebook/Twitter 等 IP）
- 强制走 Vercel anycast（76.76.21.21 等）时 TLS 仍被重置
- 结论：当前网络环境（及许多国内网络）**无法稳定访问 Vercel**，无法从这里验证函数业务逻辑是否正确
- 另：方案 B 的本地代码改动尚未 commit/push，线上 Vercel 仍部署旧版 `api/like.mjs`

若浏览器也打不开该 URL，问题在访问性而非（或不仅是）环境变量；课程站点受众在国内时，Vercel 作点赞后端可能不可行，需改 Cloudflare Workers 等。

后台补测（curl / DNS dig）已结束：直连超时、系统 DNS 解析到 Facebook IP（`31.13.86.21` 等），与上述结论一致。

### 2026-07-31：Vercel 运行时日志根因
用户提供的 Function Log：
1. `default export returned a Response` — 运行时按 Node `(req,res)=>void` 解析，返回的 Response 被忽略
2. 随后 `Vercel Runtime Timeout Error: Task timed out after 300 seconds`

已将 `api/like.mjs` 改为具名导出 `GET` / `POST` / `OPTIONS`（Web fetch 风格）。
**需把改动 push 到 GitHub 并让 Vercel 重新部署**后才会生效。

---

## 2026-12-17：用户询问「你是什么模型」
回答：本会话运行于 Grok Build，底层模型为 **deepseek-flash**。无代码改动，README 无需更新。

---

## 2026-12-17：部署 2026 课程完整内容（PPT Ch4–Ch11 + Coding1–Coding10）

用户休息期间完成整站 2026 课程内容更新：
- 解析本地 `2026-本科生专业课` 下的 `Lect.1`–`Lect.11` 与 `编程练习1.pptx`
- 更新 `src/data/courseContent.ts`：Ch4–Ch11 取消折叠，补齐要点、章节说明与代码示例（Ch4 PyTorch 基础、Ch5 深度学习、Ch6 海洋回归/重建、Ch7 海洋时序、Ch8 注意力预测、Ch9 海洋识别、Ch10 智能天气预报、Ch11 物理约束神经网络）
- 为 Ch4–Ch11 关键页面生成 42 幅未来感 SVG（`public/images/2026/`），`CourseContent.tsx` 图片容器调整为 `aspect-[12/5]`
- `src/sections/Labs.tsx` 扩展为 10 个 Coding Tab（Coding1–Coding10）；本地代码与轻量数据/模型归档至 `public/coding/codingX/`；按要求跳过 >1GB/大体积数据文件并在卡片中注明
- 构建验证：`npm run build` 通过；浏览器实测 11 个章节 Tab 与 10 个 Coding Tab 均渲染正常，全部 SVG 与下载链接返回 200
- 更新 `README.md` 课程内容与目录说明

---

## 2026-12-17：新增匿名课程反馈入口 + 修复首页课程大纲下载

- 从 `Lect.1` PPT 第 8 页提取反馈二维码（125×125，4× 最近邻放大为 `public/images/feedback/feedback-qr.png`）与马里奥问号砖块（`mario-question-block.png`）
- 新增 `src/sections/Feedback.tsx`：深色赛博风格匿名反馈区，含问号砖块浮动/点击动效、纸条样式二维码卡片、放大二维码弹窗、红字「必须包含负面评价或建议！」与抽奖说明；在 `page.tsx` 注册并加入 `Navbar`「课程反馈」锚点
- 修复首页「查看课程大纲」下载 404：`Hero.tsx` 中原先使用根路径 `/files/...`，在 GitHub Pages 子路径下失效，已改为 `getImagePath('/files/...')`
- 构建与浏览器验证：`npm run build` 通过，反馈区图片与弹窗正常，课程大纲链接返回 200
- 更新 `README.md` 网站内容与目录说明

---

## 2026-12-17：新增「为什么要学习 AI 海洋学」AI 斩杀线理论动态模块

- 来源：`C:\Users\scent\工作Sync\Meeting\20261202-厦大AIO教学研讨\卢文芳AIO教学分享-AI-killing.pptx`（6 页）
- 新增 `src/sections/WhyAiOcean.tsx` 与 `src/data/cullingCurve.ts`，插入在 `About` 与 `CourseContent` 之间，并在 `Navbar` 加入「为什么学AI」锚点
- 六步逐步演示：Vibe Coding 序幕 → Logistic 学习曲线 S(t) → 斩杀判定（L ≤ S_AI 或 t_cross > 80）→ 三种 AI 能力线（34/58/95 与 5.4%/46.6%/99.2%）→ 三类生存者 → 蒙特卡洛实验（60/78/105 阈值）
- 支持上一步/下一步、步骤条直达、自动演示（6.5s/步）与重新播放；含 SVG 曲线动画、路径绘制、发光/脉冲标记与步骤切换过渡
- 蒙特卡洛数据由 Python 按 AIculting.py 口径复算（N=500、seed=42、T=80），与 PPT 数值完全一致
- 响应式处理：移动端图表支持横向滑动并附带提示；字体与图表标签做了碰撞检查，构建与浏览器验证通过
- 更新 `README.md` 网站内容与目录结构说明

---

## 2026-12-17：修复点赞功能并把现有值加 100（52 → 152）

- 排查：`public/likes.json` 为 52，但 `https://likes.aioceanography.top/api/like` 与 `raw.githubusercontent.com` 在当前网络下连接被重置/超时，导致前端读不到远程数、写入失败后回滚，页面停留在 localStorage 的旧值
- 改用国内可直连且支持 CORS 的 Abacus 免费计数器：命名空间 `ai-oceanography-course`、key `likes`，通过 `/get` 读取、`/hit` 原子 +1；已把计数初始化为 152（既有 52 + 100）
- 重写 `src/lib/likesRemote.ts`：多级读取回退（Abacus → 自建 API → jsDelivr `public/likes.json` → GitHub raw → localStorage），写入优先 Abacus `/hit`，失败再回退自建 API POST，全部失败才回滚；请求统一加 8s 超时
- 同步 `public/likes.json` 为 152；更新 README、`.env.example` 说明
- 验证：线上/本地读取均显示 152；点击后计数 +1、按钮置灰、localStorage 同步（用 mock 响应验证，避免污染真实计数）；Abacus 真实 GET /hit 接口均验证可用
- 构建与浏览器验证通过

---

## 2026-12-30：按用户标注调整课程反馈文案

- 删除顶部「匿名通道 · ANONYMOUS FEEDBACK」徽章与副标题
- 主标题改为「扫描二维码反馈您的想法」（保留渐变字样式）
- 提示卡改为「批判性建议或负面评价更受欢迎！」，「我们会」改为「我会」
- 匿名说明改为「不收集任何信息，放心说出真实想法。」
- 删除「隐藏奖励」卡片（含 Gift 图标引用）及纸条/弹窗中的抽奖、扫码说明文字
- 弹窗提示同步为「批判性建议或负面评价更受欢迎！」；README 反馈说明同步更新

---

## 2026-12-30：删除课程内容区副标题

- 移除 `src/sections/CourseContent.tsx` 中「依据 2026 年课程课件整理：关键知识点 + 未来感图示，系统梳理人工智能与海洋科学的交叉内容」副标题段落，并去除主标题多余的下边距

---

## 2026-12-30：页脚中山大学外部链接改为个人网站

- `src/sections/Footer.tsx` 页脚底部「中山大学」链接（原 `https://www.sysu.edu.cn`）改为「个人网站」并指向 `https://scenty.github.io/personal/#/`，保留「海洋科学学院」链接不变
