# 人工智能海洋学课程网站

> 《人工智能海洋学》课程官方主页，由中山大学海洋科学学院 **卢文芳** 老师授课。
> 
> 在线访问：[https://scenty.github.io/AI-Oceanography-Course/](https://scenty.github.io/AI-Oceanography-Course/)

---

## 网站概述

本网站是一个基于 **React + TypeScript + Vite** 构建的单页应用（SPA），采用深色海洋主题视觉风格，用于展示课程信息、教学资源与编程实践内容。网站部署在 **GitHub Pages** 上，支持点赞互动与 JupyterLite 在线编程环境。

---

## 网站内容

网站采用长滚动单页设计，通过顶部导航栏的锚点快速定位到各模块：

### 1. Hero 首屏
- 全屏 Canvas 粒子动画背景
- 课程主标题与副标题
- 点赞动效与实时计数

### 2. 课程介绍（About）
- 课程定位与目标
- 教学特色与考核方式

### 3. 为什么要学习 AI 海洋学（WhyAiOcean）
- 依托「AI 斩杀线理论」的六步动态演示模块，位于课程介绍与课程内容之间
- 步骤：序幕 Vibe Coding → Logistic 学习曲线 → 斩杀判定 → 三种 AI 能力线 → 三类生存者 → 蒙特卡洛实验
- 支持逐步切换、自动演示与进度导航；学习曲线与蒙特卡洛斩杀率曲线均由 SVG 实时绘制
- 模型数据来源：`src/data/cullingCurve.ts`（与 `AI-Killing/AIculting.py` 的 N=500、seed=42、T=80 口径一致）

### 4. 课程内容（Course Content）
- **11 章理论课程**（Ch1–Ch11），以 Tab 方式切换浏览，全部章节内容均展开可读
- 涵盖：人工智能概述、海洋大数据、神经网络基础、PyTorch 基础、深度学习、海洋回归/时序/预测/识别、智能天气预报、物理约束神经网络
- 第 4–11 章配有 **42 幅未来感 SVG 示意图**（位于 `public/images/2026/`），关键页面提炼为图示 + 要点文字

### 5. 编程实践（Labs）
- **10 章实验课程**（Coding1–Coding10），对应从基础、数据下载分析、线性模型、手搓 NN、PyTorch、CNN 到重建、时间序列、时空序列、PINN 的完整实践链
- 提供 `.py` 源码、`.ipynb` 笔记本与轻量数据/模型文件下载
- 部分实验内嵌 **JupyterLite** 在线环境，可直接在浏览器中运行 Python 代码
- 需要超大数据集（>1GB，如全球风浪月平均 NetCDF、Argo 数据）的练习不在仓库同步，页面中附有本地运行说明

### 6. 对外教学（External Teaching）
- AIO5 论坛、MARINE Summer School 等活动资料与照片

### 7. 授课教师（Instructor）
- 教师名片、研究方向与联系方式

### 8. 课程反馈（Feedback）
- 匿名课程反馈入口，素材来自第一章课件（反馈二维码纸条 + 马里奥问号砖块）
- 点击问号砖块或二维码可放大弹出反馈二维码，附「必须包含负面评价或建议！」提示与抽奖说明
- 资源位于 `public/images/feedback/`（`feedback-qr.png`、`mario-question-block.png`）

### 9. 页脚（Footer）
- 快速导航链接
- 外部资源链接
- 点赞数展示

---

## 项目结构

```
AI-Oceanography-Course/
├── .github/workflows/deploy.yml   # GitHub Actions CI/CD：自动构建并部署到 GitHub Pages
├── api/
│   └── like.mjs                   # ⚠️ 旧 Vercel 点赞函数（已停用，保留作参考）
├── cloudflare/
│   └── like-worker.js             # ⚠️ 旧 Cloudflare Worker（已停用，保留作参考）
├── edge-functions/
│   └── api/
│       └── like.js                # EdgeOne Pages Edge Function：点赞计数器（当前使用）
├── public/                        # 静态资源（构建时复制到 dist）
│   ├── images/                    # 课程配图（含 2026/ 42 幅未来感 SVG 图示、feedback/ 反馈二维码与问号砖块）
│   ├── files/                     # 教学大纲、PDF 讲义
│   ├── external-teaching/         # 对外教学活动照片与大纲
│   ├── coding/                    # 学生编程练习（coding1–coding10，含 .py/.ipynb/轻量数据与模型）
│   ├── notebook/                  # Jupyter 笔记本（学生版，部分空白）
│   └── likes.json                 # 点赞数数据源
├── src/
│   ├── main.tsx                   # React 应用入口
│   ├── page.tsx                   # 根组件：组合所有 Section，管理全局点赞状态
│   ├── index.css                  # 全局样式：Tailwind 指令、CSS 变量、深色主题
│   ├── components/
│   │   ├── Navbar.tsx             # 顶部固定导航栏
│   │   ├── ParticleBackground.tsx # Canvas 粒子背景动画
│   │   ├── ScrollReveal.tsx       # 滚动进入动画包装器
│   │   └── ui/                    # shadcn/ui 基础组件（50+）
│   ├── sections/                  # 页面区块组件
│   │   ├── Hero.tsx
│   │   ├── About.tsx
│   │   ├── WhyAiOcean.tsx         # AI 斩杀线理论六步动态演示模块
│   │   ├── CourseContent.tsx
│   │   ├── Labs.tsx
│   │   ├── ExternalTeaching.tsx
│   │   ├── Instructor.tsx
│   │   ├── Footer.tsx
│   │   ├── Syllabus.tsx           # （已开发，暂未引用）
│   │   └── Resources.tsx          # （已开发，暂未引用）
│   ├── data/
│   │   ├── courseContent.ts       # 课程核心数据：11 章理论内容 + 未来感图示映射
│   │   └── cullingCurve.ts        # AI 斩杀线蒙特卡洛模拟数据（S_AI = 0..110）
│   ├── hooks/
│   │   └── use-mobile.ts          # 移动端检测 Hook
│   └── lib/
│       ├── utils.ts               # cn() 工具 + getImagePath() 路径适配
│       └── likesRemote.ts         # 点赞 localStorage + 远程同步逻辑
├── AI-Killing/                    # 独立 Python 研究脚本（与主站无集成）
├── vite.config.ts
├── tailwind.config.js
├── tsconfig.json
└── package.json
```

---

## 技术栈

| 层级 | 技术 |
|------|------|
| 框架 | React 19 + TypeScript ~5.9 |
| 构建工具 | Vite 7 |
| UI 组件 | shadcn/ui（new-york 风格）+ Radix UI |
| 样式 | Tailwind CSS 3.4 + PostCSS |
| 动画 | Framer Motion + Canvas 原生粒子系统 |
| 图标 | lucide-react |
| 图表 | recharts |
| 笔记本引擎 | JupyterLite（Pyodide 内核） |
| 部署 | GitHub Pages |
| 点赞后端 | 腾讯 EdgeOne Pages Edge Function |

---

## 本地开发

```bash
# 安装依赖
npm ci

# 启动开发服务器（http://127.0.0.1:5173）
npm run dev

# 类型检查 + 生产构建（输出到 dist/）
npm run build

# 预览生产构建
npm run preview

# 代码检查
npm run lint
```

---

## 2026 课程内容更新说明

- 依据 `2026-本科生专业课` 课件更新 Ch4–Ch11 课程内容（PyTorch 基础 → 深度学习 → 海洋重建 → 时序 → 注意力预测 → 识别 → 智能天气预报 → PINN）
- 为 Ch4–Ch11 各章关键页面制作 42 幅独立 SVG 图示（深色海洋/赛博风格，统一标题、卡片、芯片标签与发光效果）
- 编程实践扩展为 Coding1–Coding10，本地脚本与轻量资源已归档到 `public/coding/codingX/`
- 大体积数据集（>1GB，如 `Global_wind_monthly.nc` 等）按要求**不纳入仓库**，相应实验卡片中已注明本地运行与数据获取方式

---

## 点赞计数器说明

前端主数据源为 **Abacus 免费计数器**（`https://abacus.jasoncameron.dev`，国内可直连、支持 CORS，无需密钥）：
- 读取：`GET /get/ai-oceanography-course/likes`
- 点赞：`GET /hit/ai-oceanography-course/likes`（原子 +1，返回最新总数）
- 命名空间 `ai-oceanography-course` / key `likes`，2026-12-17 已将既有 52 赞 +100 初始化为 **152**

前端读取/写入均带多级回退：Abacus → 自建 EdgeOne 接口（`VITE_LIKES_API_URL`）→ jsDelivr 上的 `public/likes.json` → GitHub raw → localStorage。
其中自建的 **腾讯 EdgeOne Pages Edge Function** 接口（`edge-functions/api/like.js`）因 `likes.aioceanography.top` 当前在国内网络被重置，仅作为备用路径保留；GitHub PAT 等密钥仍只留在服务端，不会打进前端包。

```text
│   └── like-worker.js             # ⚠️ 旧 Cloudflare Worker（已停用，保留作参考）
```

> Vercel / Cloudflare Workers 因国内网络无法稳定访问 `*.vercel.app` / `*.workers.dev`（DNS 污染）而弃用，代码保留作参考。
> 原现网接口 `https://likes.aioceanography.top/api/like` 目前不可达，已降级为备用。

### 1. 创建 GitHub PAT（如已有可跳过）

GitHub → **Settings → Developer settings → Personal access tokens**：
- Classic token：勾选 `repo`（含 contents 读写）
- Fine-grained token：只授权 `AI-Oceanography-Course` 仓库，开 **Contents: Read and write**

### 2. 部署 EdgeOne Pages 函数

#### 导入仓库

1. 打开 [腾讯云 EdgeOne Pages 控制台](https://console.cloud.tencent.com/edgeone/pages)（需实名认证，免费额度足够）
2. **创建项目 → 关联 GitHub 仓库**，授权后选择 `scenty/AI-Oceanography-Course`
3. 平台会自动识别 `edge-functions/` 目录：`edge-functions/api/like.js` → 路由 `/api/like`

#### 配置环境变量

项目 → **项目设置 → 环境变量**：

| 变量 | 值 |
|------|-----|
| `LIKES_GITHUB_PAT` | 第 1 步申请的 GitHub PAT |
| `LIKES_GH_OWNER` | `scenty` |
| `LIKES_GH_REPO` | `AI-Oceanography-Course` |

可选：`LIKES_GH_BRANCH`（默认 `main`）、`LIKES_JSON_PATH`（默认 `public/likes.json`）

#### 绑定自定义域名（必须）

⚠️ EdgeOne 默认分配的 `*.edgeone.cool` 域名**只是 3 小时有效的预览链接**（控制台"预览"按钮续期），不能用于生产。必须绑定自有域名：

1. 准备一个域名（本项目用 `aioceanography.top`）
2. 首次添加域名时按提示做**归属权验证**：在域名解析商处添加指定的 TXT 记录
3. 项目加速区域设为 **全球可用区（不含中国大陆）**——此区域绑定自定义域名无需 ICP 备案
4. 添加自定义域名 `likes.aioceanography.top`，按提示在解析商处加 **CNAME** 记录指向 EdgeOne 目标值
5. 等待证书自动签发（几分钟到半小时）；签好前浏览器会报 HTTPS 隐私错误，属正常

#### 验证

```bash
curl https://likes.aioceanography.top/api/like
# 应返回 {"count":N,"ok":true}
curl -X POST https://likes.aioceanography.top/api/like
# count 应递增
```

排错：
- `{"ok":false,"reason":"not_configured"}`：环境变量没配或名字打错，改完需重新部署
- `502`：PAT 权限不足、过期，或 `LIKES_GH_OWNER` / `LIKES_GH_REPO` 写错
- `401 UNAUTHORIZED`：访问的是 `*.edgeone.cool` 预览域名且凭证过期，应改用自定义域名

### 3. 配置前端构建

在 GitHub 仓库 **Settings → Secrets and variables → Actions** 中，把 `VITE_LIKES_API_URL` 设为：

- `VITE_LIKES_API_URL` = `https://likes.aioceanography.top/api/like`（注意带 `/api/like`）

然后 push 到 `main` 或在 Actions 页面手动 **Re-run** 最近一次 Deploy 工作流。本地开发可复制 `.env.example` 为 `.env.local`。

> 点赞写入会更新 `public/likes.json`；工作流已对它 `paths-ignore`，避免每次点赞触发整站重部署。

### 4. 说明

- 前端有 24h 防重复点赞（localStorage `aio_liked_at`），清除该键可重置
│   └── like-worker.js             # ⚠️ 旧 Cloudflare Worker（已停用，保留作参考）
