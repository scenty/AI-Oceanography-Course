import { useMemo, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { ScrollReveal } from '@/components/ScrollReveal';
import { Card, CardContent } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { 
  FileCode, 
  Calculator, 
  Brain,
  Database,
  Waves,
  Cpu,
  Play,
  Download,
  ExternalLink,
  ScanSearch,
  Layers,
  Activity,
  Orbit,
  Sparkles
} from 'lucide-react';

const difficultyLabels = {
  beginner: { label: '入门', color: 'bg-green-500/20 text-green-400 border-green-500/30' },
  intermediate: { label: '进阶', color: 'bg-yellow-500/20 text-yellow-400 border-yellow-500/30' },
  advanced: { label: '高级', color: 'bg-red-500/20 text-red-400 border-red-500/30' },
};

type LabDifficulty = keyof typeof difficultyLabels;
type LabMaterial = { label: string; href: string; kind: 'py' | 'ipynb' | 'other' };

type LabItem = {
  id: string;
  title: string;
  description: string;
  difficulty: LabDifficulty;
  topics: string[];
  notebook?: string;
  materials: LabMaterial[];
  note?: string;
};

type Chapter = {
  id: string;
  title: string;
  icon: typeof Calculator;
  summary: string;
  items: LabItem[];
};

function withBase(pathname: string) {
  const base = import.meta.env.BASE_URL;
  const cleaned = pathname.startsWith('/') ? pathname.slice(1) : pathname;
  return `${base}${cleaned}`;
}

function getJupyterLiteUrl(notebook?: string) {
  const base = import.meta.env.BASE_URL;
  const theme = 'JupyterLab%20Dark';

  if (import.meta.env.DEV) {
    // 本地开发用官方 Demo（不预置文件）
    return `https://jupyterlite.github.io/demo/lab/index.html?theme=${theme}`;
  }

  // 生产：使用本站构建产物 public/jupyterlite（CI 里构建并随 dist 发布）
  // 注意：notebook 文件会被 jupyter lite build --contents public/notebook 预置到文件系统根目录（通常在 files/ 下可见）
  // path 参数：打开时定位到某个文件（如果不支持，会退回到文件树手动打开）
  const pathParam = notebook ? `&path=${encodeURIComponent(notebook)}` : '';
  return `${base}jupyterlite/lab/index.html?theme=${theme}${pathParam}`;
}

const chapters: Chapter[] = [
  {
    id: 'Coding1',
    title: 'Coding1 - 基础',
    icon: Calculator,
    summary: 'Python / NumPy / Matplotlib 基础与向量化思维（课前热身）',
    items: [
      {
        id: 'Code1.0',
        title: '基本操作（50 Quizzes）',
        description: '复习 Python 与 NumPy/Matplotlib 核心操作，为后续练习打基础。',
        difficulty: 'beginner',
        topics: ['Python', 'NumPy', 'Matplotlib', '向量化'],
        notebook: 'Student_Notebook.ipynb',
        materials: [
          { label: '练习代码（.py）', href: '/coding/coding1/Code1.0 - 基本操作.py', kind: 'py' },
          { label: '合并脚本（Code1.py）', href: '/coding/coding1/Code1.py', kind: 'py' },
          { label: '练习 Notebook（.ipynb）', href: '/notebook/Student_Notebook.ipynb', kind: 'ipynb' },
        ],
        note: '在线运行：部署站点可直接打开预置 Notebook；本地开发环境可能需要手动打开/上传。',
      },
      {
        id: 'Code1.1',
        title: 'NumPy 基础练习（Q）',
        description: '数组创建、索引、切片、统计与广播等 NumPy 基础练习，附参考答案。',
        difficulty: 'beginner',
        topics: ['NumPy', '索引切片', '统计', '广播'],
        materials: [
          { label: '练习代码（Q）.py', href: '/coding/coding1/Code1.1 - numpy基础练习 - Q.py', kind: 'py' },
          { label: '参考答案.py', href: '/coding/coding1/Code1.1 - numpy基础练习.py', kind: 'py' },
        ],
      },
      {
        id: 'Code1.2',
        title: 'NumPy 进阶练习（Q）',
        description: '向量化、数组翻转、差分与随机数组操作等进阶练习，附参考答案。',
        difficulty: 'intermediate',
        topics: ['NumPy', '向量化', '差分', '性能'],
        materials: [
          { label: '练习代码（Q）.py', href: '/coding/coding1/Code1.2 - numpy进阶练习 - Q.py', kind: 'py' },
          { label: '参考答案.py', href: '/coding/coding1/Code1.2 - numpy进阶练习.py', kind: 'py' },
        ],
      },
    ],
  },
  {
    id: 'Coding2',
    title: 'Coding2 - 数据下载和分析',
    icon: Waves,
    summary: 'ERA5 数据下载、读取与基础处理（xarray / netCDF）',
    items: [
      {
        id: 'Code2.0',
        title: '下载数据及处理',
        description: '读取风/浪数据并完成基础处理（包含 TODO）。',
        difficulty: 'intermediate',
        topics: ['xarray', 'netCDF', '可视化'],
        materials: [
          { label: '练习代码（.py）', href: '/coding/coding2/Code2. 下载数据及处理.py', kind: 'py' },
        ],
      },
      {
        id: 'get_data',
        title: 'get_data（CDS API 下载脚本）',
        description: '通过 CDS API 下载 ERA5 月平均数据（需配置 cdsapi key）。',
        difficulty: 'intermediate',
        topics: ['cdsapi', '数据下载', 'ERA5'],
        materials: [{ label: '脚本（.py）', href: '/coding/coding2/get_data.py', kind: 'py' }],
        note: '本地 ERA5 月平均数据体积较大（Global_wind_monthly.nc 约 3.7GB、Global_wave_monthly.nc 约 787MB），未随站点同步；请按脚本自行下载或从课程共享盘获取。',
      },
    ],
  },
  {
    id: 'Coding3',
    title: 'Coding3 - 简单的线性模型',
    icon: Brain,
    summary: '从格点搜索到梯度下降：线性模型优化入门',
    items: [
      {
        id: 'Code3.1-Q1',
        title: 'Q1 GridSearch',
        description: '用格点搜索寻找最优参数（含可视化）。',
        difficulty: 'intermediate',
        topics: ['线性回归', '格点搜索', '代价函数'],
        notebook: 'L3_1_LinearModel.ipynb',
        materials: [
          { label: '练习代码（.py）', href: '/coding/coding3/Code3.1 - 线性模型及其优化 - Q1 - GridSearch.py', kind: 'py' },
          { label: '练习 Notebook（.ipynb）', href: '/notebook/L3_1_LinearModel.ipynb', kind: 'ipynb' },
        ],
        note: 'Notebook 版本包含更适合在线运行的分步结构；.py 版本用于本地/Spyder。',
      },
      {
        id: 'Code3.1-Q2',
        title: 'Q2 GradientDescent',
        description: '用梯度下降最小化损失函数（含可视化）。',
        difficulty: 'intermediate',
        topics: ['梯度下降', '优化', '可视化'],
        notebook: 'L3_1_LinearModel.ipynb',
        materials: [
          { label: '练习代码（.py）', href: '/coding/coding3/Code3.1 - 线性模型及其优化 - Q2 - GradientDescent.py', kind: 'py' },
          { label: '参考完成版.py', href: '/coding/coding3/Code3.1 - 线性模型及其优化 - 完成版.py', kind: 'py' },
          { label: '练习 Notebook（.ipynb）', href: '/notebook/L3_1_LinearModel.ipynb', kind: 'ipynb' },
        ],
      },
    ],
  },
  {
    id: 'Coding4',
    title: 'Coding4 - 手搓NN',
    icon: Cpu,
    summary: '手写前向/反向传播，理解 NN 的核心计算图',
    items: [
      {
        id: 'Code4.1-Q',
        title: '手搓 NN 模型及其优化（Q）',
        description: '补全激活函数、前向传播、反向传播并训练。',
        difficulty: 'advanced',
        topics: ['反向传播', '梯度', '训练循环'],
        notebook: 'L4_1_ManualNN.ipynb',
        materials: [
          { label: '练习代码（.py）', href: '/coding/coding4/Code4.1 - 手搓NN模型及其优化 - Q.py', kind: 'py' },
          { label: '参考答案.py', href: '/coding/coding4/Code4.1 - 手搓NN模型及其优化.py', kind: 'py' },
          { label: '练习 Notebook（.ipynb）', href: '/notebook/L4_1_ManualNN.ipynb', kind: 'ipynb' },
        ],
      },
      {
        id: 'L4.2',
        title: '向量化 NN（Notebook）',
        description: '批量前向/反向传播向量化，实现更高效训练。',
        difficulty: 'advanced',
        topics: ['向量化', '批量梯度', '性能优化'],
        notebook: 'L4_2_VectorizedNN.ipynb',
        materials: [
          { label: '练习 Notebook（.ipynb）', href: '/notebook/L4_2_VectorizedNN.ipynb', kind: 'ipynb' },
          { label: '向量化参考代码.py', href: '/coding/coding4/Code4.1 - 手搓NN模型及其优化 - 矢量化.py', kind: 'py' },
          { label: '扩展版本（10 隐藏层）.py', href: '/coding/coding4/Code4.1 - 手搓NN模型及其优化 - 10.py', kind: 'py' },
        ],
      },
    ],
  },
  {
    id: 'Coding5',
    title: 'Coding5 - Pytorch',
    icon: Database,
    summary: 'PyTorch 张量、DataLoader 与训练流程',
    items: [
      {
        id: 'Code5.1-Q',
        title: 'PyTorch 基础练习（Q）',
        description: '张量操作、基础训练循环（含 TODO）。',
        difficulty: 'intermediate',
        topics: ['Tensor', 'autograd', '基础训练'],
        materials: [
          { label: '练习代码（.py）', href: '/coding/coding5/Code5.1 - PyTorch基础练习 - Q.py', kind: 'py' },
        ],
      },
      {
        id: 'Code5.2-Q',
        title: 'PyTorch 进阶练习（Q）',
        description: '更完整的模型训练与工程化要点（含 TODO）。',
        difficulty: 'intermediate',
        topics: ['GPU', '保存加载', '训练技巧'],
        materials: [
          { label: '练习代码（.py）', href: '/coding/coding5/Code5.2 - PyTorch进阶练习 - Q.py', kind: 'py' },
        ],
      },
      {
        id: 'Code5.3',
        title: '手搓 NN（PyTorch 版）',
        description: '将手搓 NN 迁移到 PyTorch 版本训练流程。',
        difficulty: 'intermediate',
        topics: ['nn.Module', '优化器', '训练循环'],
        materials: [
          { label: 'PyTorch 版（.py）', href: '/coding/coding5/Code5.3 - 手搓NN模型及其优化 - PyTorch版.py', kind: 'py' },
          { label: 'PyTorch 版 - 3 个输入（.py）', href: '/coding/coding5/Code5.3 - 手搓NN模型及其优化 - PyTorch版 - 3个输入.py', kind: 'py' },
        ],
      },
      {
        id: 'Code5.4',
        title: 'show_dataloader',
        description: 'DataLoader 使用演示与数据批处理流程。',
        difficulty: 'beginner',
        topics: ['Dataset', 'DataLoader'],
        materials: [
          { label: '示例代码（.py）', href: '/coding/coding5/Code5.4 - PyTorch_show_dataloader.py', kind: 'py' },
        ],
      },
    ],
  },
  {
    id: 'Coding6',
    title: 'Coding6 - CNN',
    icon: ScanSearch,
    summary: '卷积神经网络实战：LeNet 手写数字识别与卷积核差分算子验证',
    items: [
      {
        id: 'Code6.1-Q',
        title: 'LeNet 手写数字识别（Q）',
        description: '补全 LeNet 网络结构，在 MNIST 上完成训练、测试与精度评估。',
        difficulty: 'intermediate',
        topics: ['CNN', 'LeNet', 'MNIST', 'PyTorch'],
        materials: [
          { label: '练习代码（Q）.py', href: '/coding/coding6/Code6.1 - LeNet - Q.py', kind: 'py' },
          { label: '参考完成版.py', href: '/coding/coding6/Code6.1 - LeNet.py', kind: 'py' },
        ],
        note: 'MNIST 数据由 torchvision 首次运行时自动下载，站点未同步 data/MNIST（约 66MB）。',
      },
      {
        id: 'Code6.2-Q',
        title: 'numpy 地转差分与卷积核验证（Q）',
        description: '用 numpy 计算地转流差分，并设计卷积核验证一阶/二阶差分的学习效果。',
        difficulty: 'advanced',
        topics: ['地转平衡', '差分', '卷积核', 'SSH'],
        materials: [
          { label: '练习代码（Q）.py', href: '/coding/coding6/Code6.2  - numpy地转差分 - Q.py', kind: 'py' },
          { label: '参考完成版.py', href: '/coding/coding6/Code6.2  - numpy地转差分.py', kind: 'py' },
        ],
        note: '脚本读取 ../Data/dt_global_allsat_phy_l4_20211209_20220422.nc（约 10MB），可放入本地 Data 目录后运行。',
      },
    ],
  },
  {
    id: 'Coding7',
    title: 'Coding7 - 重建问题',
    icon: Layers,
    summary: 'U-Net 深海遥感重建：OHC = U-Net(SST, SSH, land_mask)',
    items: [
      {
        id: 'Code7.1-Q',
        title: 'DORS U-Net 重建（Q）',
        description: '补全 U-Net 编码器、解码器与跳跃连接，完成海洋热含量 OHC 三维重建。',
        difficulty: 'advanced',
        topics: ['U-Net', 'DORS', 'OHC', '海洋重建'],
        materials: [
          { label: '练习代码（Q）.py', href: '/coding/coding7/Code7.1 - DORS - unet - Q.py', kind: 'py' },
          { label: '参考完成版.py', href: '/coding/coding7/Code7.1 - DORS - unet.py', kind: 'py' },
          { label: '预测与可视化.py', href: '/coding/coding7/Code7.1 - DORS - unet - predict.py', kind: 'py' },
          { label: 'U-Net 模型.py', href: '/coding/coding7/unet_model.py', kind: 'py' },
          { label: 'U-Net 模块.py', href: '/coding/coding7/unet_parts.py', kind: 'py' },
        ],
        note: '训练数据 ../Data/Argo_data2005-2018 2000 new.mat（约 184MB）体积较大，未随站点同步；请从课程共享盘获取。',
      },
    ],
  },
  {
    id: 'Coding8',
    title: 'Coding8 - 时间序列问题',
    icon: Activity,
    summary: 'LSTM 径流预测：7 天历史 → 7 天未来，含自回归基准与长时序推理',
    items: [
      {
        id: 'Code8',
        title: 'LSTM 径流预测',
        description: '构建 LSTM 模型，完成博罗站径流序列的训练、可视化与长时序滚动预测。',
        difficulty: 'advanced',
        topics: ['LSTM', '时间序列', '径流预测', 'BPTT'],
        materials: [
          { label: '训练代码（.py）', href: '/coding/coding8/Code8 - LSTM.py', kind: 'py' },
          { label: '预报推理代码.py', href: '/coding/coding8/forecast.py', kind: 'py' },
          { label: '博罗站数据.xlsx', href: '/coding/coding8/博罗.xlsx', kind: 'other' },
          { label: '石角站数据.xlsx', href: '/coding/coding8/石角.xlsx', kind: 'other' },
          { label: '高要站数据.xlsx', href: '/coding/coding8/高要.xlsx', kind: 'other' },
          { label: '预训练权重.pth', href: '/coding/coding8/0628_7_log_bolo.pth', kind: 'other' },
        ],
        note: '站点数据与权重文件均较小（< 1MB），已随练习同步。',
      },
    ],
  },
  {
    id: 'Coding9',
    title: 'Coding9 - 时空序列问题',
    icon: Orbit,
    summary: 'ConvLSTM / Transformer / ViT 时空场预测实践：从 DORS OHC 到编码-解码器',
    items: [
      {
        id: 'Code9.1-Q',
        title: 'DORS ConvLSTM 时空预测（Q）',
        description: '分析 series_to_superised_out_4d 的序列构造，实现 3 天历史输入并完成 ConvLSTM 训练与预测。',
        difficulty: 'advanced',
        topics: ['ConvLSTM', '时空序列', 'DataLoader', 'DORS'],
        materials: [
          { label: '练习主程序（Q）.py', href: '/coding/coding9/Lect9.1 - DORS - ConvLSTM.py', kind: 'py' },
          { label: 'ConvLSTM 基础模块.py', href: '/coding/coding9/convlstm.py', kind: 'py' },
          { label: 'U-Net 基准.py', href: '/coding/coding9/UNet.py', kind: 'py' },
          { label: '编码-解码器.py', href: '/coding/coding9/CL/Encode2Decode.py', kind: 'py' },
          { label: 'ConvLSTM 单元.py', href: '/coding/coding9/CL/convLSTM_cell.py', kind: 'py' },
          { label: '下采样模块.py', href: '/coding/coding9/CL/DownSampler.py', kind: 'py' },
          { label: '上采样模块.py', href: '/coding/coding9/CL/UpSampler.py', kind: 'py' },
          { label: 'ConditionTime.py', href: '/coding/coding9/CL/ConditionTime.py', kind: 'py' },
          { label: 'TimeDistributed.py', href: '/coding/coding9/CL/TimeDistributed.py', kind: 'py' },
        ],
        note: '依赖 ../Data/Argo_data2005-2018 2000 new.mat（约 184MB，未同步）。',
      },
      {
        id: 'Code9.2',
        title: 'Transformer / ViT / U-Net 模型',
        description: '对比 Transformer、Vision Transformer 与 U-Net 在海洋重建/预测任务中的实现。',
        difficulty: 'advanced',
        topics: ['Transformer', 'ViT', 'U-Net', '注意力'],
        materials: [
          { label: 'Transformer.py', href: '/coding/coding9/Transformer.py', kind: 'py' },
          { label: 'ViT.py', href: '/coding/coding9/ViT.py', kind: 'py' },
          { label: 'UNet.py', href: '/coding/coding9/UNet.py', kind: 'py' },
        ],
      },
      {
        id: 'Code9.3',
        title: 'ConvLSTM 预测与可视化工具',
        description: '加载训练权重完成预测，并用密度对比图评估重建效果。',
        difficulty: 'advanced',
        topics: ['预测', '密度图', '模型权重'],
        materials: [
          { label: '预测脚本.py', href: '/coding/coding9/Lect9.1 - DORS - ConvLSTM - predict.py', kind: 'py' },
          { label: '工具函数.py', href: '/coding/coding9/tools.py', kind: 'py' },
          { label: '密度图.py', href: '/coding/coding9/density_plot.py', kind: 'py' },
          { label: 'ConvLSTM 权重（1000）.pth', href: '/coding/coding9/ConvLSTM2_1000.pth', kind: 'other' },
          { label: 'ConvLSTM 权重（1500）.pth', href: '/coding/coding9/ConvLSTM_1500.pth', kind: 'other' },
        ],
      },
    ],
  },
  {
    id: 'Coding10',
    title: 'Coding10 - PINN',
    icon: Sparkles,
    summary: '物理信息神经网络：一维热传导方程数值解、PINN 损失与参数敏感性',
    items: [
      {
        id: 'Code10.1',
        title: 'PINN 求解一维热传导方程（Q）',
        description: '补全 PINN 的物理约束损失，并比较不同采样点、噪声与参数下的表现。',
        difficulty: 'advanced',
        topics: ['PINN', '热传导方程', '自动微分', '物理约束'],
        materials: [
          { label: '练习代码（Q）.py', href: '/coding/coding10/PINN_1D_PINN-Q.py', kind: 'py' },
          { label: '参考完成版.py', href: '/coding/coding10/PINN_1D_PINN.py', kind: 'py' },
          { label: '数值差分参考解.py', href: '/coding/coding10/PINN_1D_numerical.py', kind: 'py' },
        ],
        note: '参考解 pde_numerical_solution.npy（约 12MB）未随站点同步，可运行 PINN_1D_numerical.py 重新生成。',
      },
    ],
  },
];


export function Labs() {
  const [expandedLab, setExpandedLab] = useState<string | null>(null);
  const [activeChapter, setActiveChapter] = useState<string>(chapters[0].id);

  const itemIndex = useMemo(() => {
    const m = new Map<string, LabItem>();
    for (const ch of chapters) {
      for (const item of ch.items) m.set(item.id, item);
    }
    return m;
  }, []);

  const activeItem = expandedLab ? itemIndex.get(expandedLab) ?? null : null;

  return (
    <section id="labs" className="relative py-24 bg-[#020617]">
      {/* Background */}
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_30%_70%,rgba(6,182,212,0.08),transparent_50%)]" />
      
      <div className="relative max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Header */}
        <div className="text-center mb-16">
          <ScrollReveal>
            <span className="inline-block px-3 py-1 mb-4 text-sm font-medium text-cyan-400 bg-cyan-400/10 border border-cyan-400/20 rounded-full">
              编程练习
            </span>
          </ScrollReveal>
          
          <ScrollReveal delay={0.1}>
            <h2 className="font-serif text-3xl sm:text-4xl font-bold text-white mb-4">
              动手实践，深入理解
            </h2>
          </ScrollReveal>
          
          <ScrollReveal delay={0.2}>
            <p className="text-slate-400 max-w-2xl mx-auto">
              从基础练习到深度学习应用，通过编程练习逐步掌握人工智能海洋学的核心技能
            </p>
          </ScrollReveal>
        </div>

        {/* Category Tabs */}
        <ScrollReveal delay={0.3}>
          <Tabs value={activeChapter} onValueChange={setActiveChapter} className="w-full">
            <TabsList className="flex flex-wrap justify-center gap-2 bg-transparent mb-8 h-auto">
              {chapters.map((chapter) => (
                <TabsTrigger
                  key={chapter.id}
                  value={chapter.id}
                  className="data-[state=active]:bg-cyan-500/20 data-[state=active]:text-cyan-400 data-[state=active]:border-cyan-500/50 border border-slate-800 bg-[#0f172a]/80 text-slate-400 px-4 py-2 rounded-lg transition-all flex items-center gap-2"
                >
                  <chapter.icon className="w-4 h-4" />
                  <span className="text-sm">{chapter.title}</span>
                </TabsTrigger>
              ))}
            </TabsList>

            {chapters.map((chapter) => {
              return (
                <TabsContent key={chapter.id} value={chapter.id} className="mt-0">
                  <motion.div
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.4 }}
                  >
                    <div className="mb-6 text-center">
                      <p className="text-slate-400 max-w-3xl mx-auto">{chapter.summary}</p>
                    </div>
                    <div className="grid md:grid-cols-2 gap-4">
                      {chapter.items.map((lab, index) => (
                        <motion.div
                          key={lab.id}
                          initial={{ opacity: 0, y: 20 }}
                          animate={{ opacity: 1, y: 0 }}
                          transition={{ duration: 0.4, delay: index * 0.05 }}
                        >
                          <Card 
                            className={`bg-[#0f172a]/80 border-slate-800 hover:border-cyan-500/50 transition-all duration-300 cursor-pointer ${
                              expandedLab === lab.id ? 'border-cyan-500/50' : ''
                            }`}
                            onClick={() => setExpandedLab(expandedLab === lab.id ? null : lab.id)}
                          >
                            <CardContent className="p-5">
                              {/* Header */}
                              <div className="flex items-start justify-between mb-3">
                                <div className="flex items-center gap-3">
                                  <div className="w-10 h-10 rounded-lg bg-cyan-500/10 flex items-center justify-center">
                                    <FileCode className="w-5 h-5 text-cyan-400" />
                                  </div>
                                  <div>
                                    <div className="flex items-center gap-2">
                                      <span className="text-xs font-mono text-slate-500">{lab.id}</span>
                                      <h4 className="text-white font-medium">{lab.title}</h4>
                                    </div>
                                    <p className="text-slate-400 text-sm">{lab.description}</p>
                                  </div>
                                </div>
                                <div className="flex items-center gap-2">
                                  <Badge 
                                    variant="outline"
                                    className={difficultyLabels[lab.difficulty].color}
                                  >
                                    {difficultyLabels[lab.difficulty].label}
                                  </Badge>
                                </div>
                              </div>

                              {/* Topics */}
                              <div className="flex flex-wrap gap-1.5 mb-3">
                                {lab.topics.map((topic) => (
                                  <span
                                    key={topic}
                                    className="px-2 py-0.5 text-xs text-slate-500 bg-slate-800/80 rounded"
                                  >
                                    {topic}
                                  </span>
                                ))}
                              </div>

                              {/* Expanded Content */}
                              <AnimatePresence>
                                {expandedLab === lab.id && (
                                  <motion.div
                                    initial={{ height: 0, opacity: 0 }}
                                    animate={{ height: 'auto', opacity: 1 }}
                                    exit={{ height: 0, opacity: 0 }}
                                    transition={{ duration: 0.3 }}
                                    className="overflow-hidden"
                                  >
                                    <div className="pt-4 border-t border-slate-800">
                                      {lab.note && (
                                        <p className="text-slate-500 text-sm mb-3">{lab.note}</p>
                                      )}

                                      {lab.materials.length === 0 ? (
                                        <div className="p-4 rounded-lg border border-dashed border-slate-700 text-slate-400 text-sm bg-slate-900/30">
                                          素材待同步（代码 / Notebook）
                                        </div>
                                      ) : (
                                        <div className="space-y-2">
                                          {lab.materials.map((m) => (
                                            <a
                                              key={m.href}
                                              href={withBase(m.href)}
                                              download={m.kind === 'ipynb' ? (lab.notebook ?? undefined) : undefined}
                                              className="flex items-center justify-between gap-3 px-4 py-3 rounded-lg bg-slate-800/50 hover:bg-slate-800 transition-colors no-underline"
                                              onClick={(e) => e.stopPropagation()}
                                            >
                                              <span className="text-slate-200 text-sm">{m.label}</span>
                                              <span className="text-slate-500 text-xs flex items-center gap-2">
                                                {m.kind === 'ipynb' ? 'Notebook' : m.kind === 'py' ? 'Python' : '文件'}
                                                <Download className="w-4 h-4" />
                                              </span>
                                            </a>
                                          ))}
                                        </div>
                                      )}

                                      {lab.notebook && (
                                        <p className="mt-3 text-xs text-cyan-400/90">
                                          下方已嵌入 JupyterLite：
                                          {import.meta.env.DEV
                                            ? '本地开发使用官方 Demo；请在 JupyterLite 中 File → Open 打开（或上传）Notebook。'
                                            : '部署站点已预置 Notebook，打开后即可直接运行，无需上传。'}
                                        </p>
                                      )}

                                      <div className="mt-4 flex flex-wrap gap-2">
                                        {lab.notebook && (
                                          <a
                                            href={`${import.meta.env.BASE_URL}notebook/${lab.notebook}`}
                                            download={lab.notebook}
                                            onClick={(e) => e.stopPropagation()}
                                            className="flex items-center gap-2 px-4 py-2 bg-slate-800 text-slate-300 rounded-lg text-sm hover:bg-slate-700 transition-colors no-underline"
                                          >
                                            <FileCode className="w-4 h-4" />
                                            下载 Notebook
                                          </a>
                                        )}
                                        <a
                                          href={getJupyterLiteUrl(lab.notebook)}
                                          target="_blank"
                                          rel="noopener noreferrer"
                                          onClick={(e) => e.stopPropagation()}
                                          className="flex items-center gap-2 px-4 py-2 bg-cyan-500/20 text-cyan-400 rounded-lg text-sm hover:bg-cyan-500/30 transition-colors no-underline"
                                        >
                                          <Play className="w-4 h-4" />
                                          打开在线 JupyterLite
                                          <ExternalLink className="w-4 h-4" />
                                        </a>
                                      </div>
                                    </div>
                                  </motion.div>
                                )}
                              </AnimatePresence>
                            </CardContent>
                          </Card>
                        </motion.div>
                      ))}
                    </div>

                    {/* 支持 Notebook 的练习展开时，全宽嵌入 JupyterLite */}
                    {activeItem?.notebook && (
                      <motion.div
                        initial={{ opacity: 0, y: 12 }}
                        animate={{ opacity: 1, y: 0 }}
                        className="mt-8 w-full space-y-3"
                      >
                        <div className="flex items-center gap-2 text-sm text-cyan-400">
                          <Play className="w-4 h-4 flex-shrink-0" />
                          <span>在线运行（JupyterLite：部署站点预置 Notebook，无需上传）</span>
                        </div>
                        <div className="rounded-xl overflow-hidden border border-slate-700 bg-slate-900/50">
                          <iframe
                            title="JupyterLite 在线 Notebook"
                            src={getJupyterLiteUrl(activeItem.notebook)}
                            className="w-full border-0"
                            style={{ height: 'min(72vh, 680px)' }}
                            sandbox="allow-scripts allow-same-origin allow-forms allow-popups allow-modals"
                            allowFullScreen
                          />
                        </div>
                        <p className="text-xs text-slate-500">
                          首次加载会下载 Python 运行环境（约数十秒）。
                          {import.meta.env.DEV
                            ? '本地开发环境使用官方 Demo：需要在 File → Open 打开（或上传）Notebook。'
                            : '部署站点已预置 Notebook：打开后即可直接运行，无需上传。'}
                        </p>
                      </motion.div>
                    )}
                  </motion.div>
                </TabsContent>
              );
            })}
          </Tabs>
        </ScrollReveal>
      </div>
    </section>
  );
}
