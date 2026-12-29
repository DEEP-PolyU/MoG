
import os
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Optional
import yaml

from models.utils.logger import logger


@dataclass
class DatasetConfig:
    corpus_path: str
    qa_path: str
    schema_path: str
    schema_path_base: str
    graph_output: str

@dataclass
class TriggersConfig:
    constructor_trigger: bool = False
    retrieve_trigger: bool = True
    mode: str = "agent"

@dataclass
class ConstructionConfig:
    max_workers: int = 32
    datasets_no_chunk: list = None
    chunk_size: int = 1000
    overlap: int = 200
    memory_optimization: Optional['MemoryOptimizationConfig'] = None
    use_batch_processing: bool = False
    batch_size: int = 100

    def __post_init__(self):
        if self.datasets_no_chunk is None:
            self.datasets_no_chunk = ["hotpot", "2wiki", "musique"]

@dataclass
class TreeCommConfig:
    embedding_model: str = "all-MiniLM-L6-v2"
    struct_weight: float = 0.3
    enable_fast_mode: bool = True
    max_total_subGraphs: int = 100

@dataclass
class SubGraphDetectionConfig:
    min_subGraph_size: int = 10
    n_clusters: Optional[int] = None
    enable_soft_clustering: bool = False
    connectivity_weight: float = 0.3
    cohesion_weight: float = 0.2
    overlap_weight: float = 0.5

@dataclass
class MemoryStrategiesConfig:
    use_sparse_matrices: bool = True
    enable_gc: bool = True
    processing_strategy: str = "hierarchical"
    disable_subgraph_construction: bool = True
    log_memory_usage: bool = True
    fallback_enabled: bool = True
    use_degree_fallback: bool = True

@dataclass
class MemoryOptimizationConfig:
    enabled: bool = True
    max_nodes_threshold: int = 20000
    sampling_ratio: float = 0.2
    max_nodes_per_batch: int = 5000
    subGraph_detection: SubGraphDetectionConfig = None
    strategies: MemoryStrategiesConfig = None

    def __post_init__(self):
        if self.subGraph_detection is None:
            self.subGraph_detection = SubGraphDetectionConfig()
        if self.strategies is None:
            self.strategies = MemoryStrategiesConfig()

@dataclass
class FAISSConfig:
    max_workers: int = 4
    device: str = "cpu"


@dataclass
class ConditionalRetrievalConfig:
    entity_budget_pct: float = 45.0
    triple_budget_pct: float = 45.0
    adjacency_budget_pct: float = 1.0
    shards_per_hub: int = 36
    selected_shards_per_hub: int = 6
    experts_per_round: int = 5
    graph_priority_top_k: int = 20
    hub_exact_names: bool = True

    def __post_init__(self):
        if type(self.hub_exact_names) is not bool:
            raise ValueError("hub_exact_names must be a boolean")
        for name in ("entity_budget_pct", "triple_budget_pct"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 50:
                raise ValueError(f"{name} must be a percentage strictly between 0 and 50")
        value = self.adjacency_budget_pct
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < self.triple_budget_pct:
            raise ValueError("adjacency_budget_pct must be nonnegative and below triple_budget_pct")
        for name, minimum in (("shards_per_hub", 1), ("selected_shards_per_hub", 1),
                              ("experts_per_round", 0), ("graph_priority_top_k", 0)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"Invalid integer value for {name}")
        if self.selected_shards_per_hub > self.shards_per_hub:
            raise ValueError("selected_shards_per_hub cannot exceed shards_per_hub")


@dataclass
class RetrievalConfig:
    top_k: int = 5
    recall_paths: int = 2
    similarity_threshold: float = 0.3
    enable_caching: bool = True
    faiss: FAISSConfig = field(default_factory=FAISSConfig)
    conditional: ConditionalRetrievalConfig = field(default_factory=ConditionalRetrievalConfig)
    final_context_top_k: int = 20
    final_original_question_slots: int = 4
    final_step_rerank: bool = True
    final_refine_tail: bool = True
    flash_final_reasoning: bool = False

@dataclass
class EmbeddingsConfig:
    model_name: str = "all-MiniLM-L6-v2"
    device: str = "cpu"
    batch_size: int = 32
    max_length: int = 512

@dataclass
class NLPConfig:
    spacy_model: str = 'en_core_web_lg' 


@dataclass
class OutputConfig:
    base_dir: str = "output"
    project_dir: str = "deepseek-v3"
    graphs_dir: str = "output/graphs_mog"
    graphs_processing_dir: str = "output/graphs_preprocessing"
    chunks_dir: str = "output/chunks"
    logs_dir: str = "output/logs"
    cache_dir: str = "output/faiss_cache"
    hub_path_name: str = "hub"
    graphs_meta_data_dir: str = "output/experiment_results"
    results_dir: str = "results"
    checkpoints_dir: str = "output/checkpoints"

@dataclass
class MoGConfig:
    min_subGraph_size: int = 20
    weight_semantic: float = 0.7
    weight_bridging: float = 0.3
    min_activated_experts: int = 5
    max_activated_experts: int = 10
    min_expert_size: int = 20
    min_hub_degree: int = 0
    hub_percentile: int = 96

@dataclass
class PerformanceConfig:
    parallel_processing: bool = True
    max_workers: int = 32
    batch_size: int = 16
    memory_optimization: bool = True

@dataclass
class EvaluationConfig:
    enable_evaluation: bool = True
    metrics: list = None
    save_detailed_results: bool = True
    
    def __post_init__(self):
        if self.metrics is None:
            self.metrics = ["accuracy", "precision", "recall", "f1"]

class ConfigManager:
    
    def __init__(self, config_path: Optional[str] = None, construction_mode="", retrieval_mode="",
                 overrides: Optional[Dict[str, Any]] = None):
        self.config_path = config_path or self._get_default_config_path()
        self.config_data: Dict[str, Any] = {}
        self.datasets: Dict[str, DatasetConfig] = {}
        self.triggers: Optional[TriggersConfig] = None
        self.construction: Optional[ConstructionConfig] = None
        self.retrieval: Optional[RetrievalConfig] = None
        self.embeddings: Optional[EmbeddingsConfig] = None
        self.nlp: Optional[NLPConfig] = None
        self.prompts: Dict[str, Any] = {}
        self.output: Optional[OutputConfig] = None
        self.mixture_of_graph: Optional[MoGConfig] = None
        self.performance: Optional[PerformanceConfig] = None
        self.evaluation: Optional[EvaluationConfig] = None
        self.memory_optimization: Optional[MemoryOptimizationConfig] = None

        self.construction_mode=construction_mode
        self.retrieval_mode=retrieval_mode

        self.load_config(overrides)
    
    def _get_default_config_path(self) -> str:
        current_dir = Path(__file__).parent
        return str(current_dir / "mog_config.yaml")
    
    def load_config(self, overrides: Optional[Dict[str, Any]] = None) -> None:
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                source = yaml.safe_load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in configuration file: {e}")

        if not isinstance(source, dict):
            raise ValueError("Configuration must be a YAML mapping")
        self._source_config = source
        self.override_config(overrides or {})
        logger.info(f"Configuration loaded successfully from {self.config_path}")

    def _resolve_output_paths(self) -> None:
        output = self.config_data.setdefault("output", {})
        defaults = OutputConfig()
        mode = self.construction_mode
        percentile = self.mixture_of_graph.hub_percentile
        hub = output.setdefault("hub_path_name", f"hub_{percentile}")
        project = Path(output.get("base_dir", defaults.base_dir)) / output.get("project_dir", defaults.project_dir)
        graphs = project / "graphs_mog"
        derived = {
            "graphs_dir": graphs / mode / hub,
            "graphs_meta_data_dir": graphs / "graphs_mog_metadata" / mode / hub,
            "cache_dir": project / "faiss_cache" / mode,
            "results_dir": project / "results" / mode / hub,
            "checkpoints_dir": project / "checkpoints",
            "graphs_processing_dir": project / "graphs_preprocessing",
            "chunks_dir": project / "chunks",
            "logs_dir": project / "logs",
        }
        for name, path in derived.items():
            output.setdefault(name, str(path))
        self.output = OutputConfig(**output)
    
    def _parse_config(self) -> None:
        datasets_data = self.config_data.get("datasets", {})
        self.datasets = {
            name: DatasetConfig(**config) 
            for name, config in datasets_data.items()
        }
        
        triggers_data = self.config_data.get("triggers", {})
        self.triggers = TriggersConfig(**triggers_data)
        
        construction_data = deepcopy(self.config_data.get("construction", {}))
        memory_opt_data = construction_data.pop("memory_optimization", {})

        self.construction = ConstructionConfig(**construction_data)

        if memory_opt_data:
            subGraph_detection_data = memory_opt_data.pop("subGraph_detection", {})
            strategies_data = memory_opt_data.pop("strategies", {})

            memory_opt_config = MemoryOptimizationConfig(**memory_opt_data)
            if subGraph_detection_data:
                memory_opt_config.subGraph_detection = SubGraphDetectionConfig(**subGraph_detection_data)
            if strategies_data:
                memory_opt_config.strategies = MemoryStrategiesConfig(**strategies_data)

            self.construction.memory_optimization = memory_opt_config

        retrieval_data = self.config_data.get("retrieval", {}).copy()
        faiss_data = retrieval_data.pop("faiss", {})
        conditional = ConditionalRetrievalConfig(**retrieval_data.pop("conditional", {}))
        self.retrieval = RetrievalConfig(faiss=FAISSConfig(**faiss_data), conditional=conditional, **retrieval_data)
        
        embeddings_data = self.config_data.get("embeddings", {})
        self.embeddings = EmbeddingsConfig(**embeddings_data)
        
        nlp = self.config_data.get("nlp", {})
        self.nlp = NLPConfig(**nlp)
        
        self.prompts = self.config_data.get("prompts", {})
        
        mog_data = self.config_data.get("mixture_of_graph", {})
        self.mixture_of_graph= MoGConfig(**mog_data)
        self._resolve_output_paths()

        
        performance_data = self.config_data.get("performance", {})
        self.performance = PerformanceConfig(**performance_data)
        
        evaluation_data = self.config_data.get("evaluation", {})
        self.evaluation = EvaluationConfig(**evaluation_data)
    
    def _validate_config(self) -> None:
        for dataset_name in self.datasets:
            dataset_config = self.get_dataset_config(dataset_name)
            if not os.path.exists(dataset_config.corpus_path):
                logger.warning(f"Corpus path not found for {dataset_name}: {dataset_config.corpus_path}")
            if not os.path.exists(dataset_config.schema_path_base):
                logger.warning(f"Schema path not found for {dataset_name}: {dataset_config.schema_path_base}")
        if self.retrieval.top_k <= 0:
            raise ValueError("top_k must be positive")
        if type(self.retrieval.final_context_top_k) is not int or not 1 <= self.retrieval.final_context_top_k <= 20:
            raise ValueError("final_context_top_k must be an integer from 1 to 20")
        if type(self.retrieval.final_original_question_slots) is not int or self.retrieval.final_original_question_slots < 0:
            raise ValueError("final_original_question_slots must be a nonnegative integer")
        if type(self.retrieval.final_step_rerank) is not bool:
            raise ValueError("final_step_rerank must be a boolean")
        if type(self.retrieval.final_refine_tail) is not bool:
            raise ValueError("final_refine_tail must be a boolean")
        if type(self.retrieval.flash_final_reasoning) is not bool:
            raise ValueError("flash_final_reasoning must be a boolean")
        if not 0 <= self.mixture_of_graph.hub_percentile <= 100:
            raise ValueError("hub_percentile must be between 0 and 100")
    
    def get_dataset_config(self, dataset_name: str, retrieval_trigger=False) -> DatasetConfig:
        if dataset_name not in self.datasets:
            raise ValueError(f"Dataset '{dataset_name}' not found in configuration")

        dataset = self.datasets[dataset_name]
        schema_path = Path(dataset.schema_path)
        if str(schema_path) == schema_path.name:
            schema_path = Path(self.output.base_dir) / self.output.project_dir / "schemas" / schema_path
        return replace(
            dataset,
            schema_path=str(schema_path),
            graph_output=os.path.join(self.output.graphs_dir, dataset.graph_output),
        )

    def get_prompt(self, category: str, prompt_type: str) -> str:
        try:
            return self.prompts[category][prompt_type]
        except KeyError:
            raise ValueError(f"Prompt not found: {category}.{prompt_type}")
    
    def get_prompt_formatted(self, category: str, prompt_type: str, **kwargs) -> str:
        template = self.get_prompt(category, prompt_type)
        try:
            return template.format(**kwargs)
        except KeyError as e:
            raise ValueError(f"Missing variable {e} for prompt {category}.{prompt_type}")
    
    def override_config(self, overrides: Dict[str, Any]) -> None:
        if not isinstance(overrides, dict):
            raise ValueError("Configuration overrides must be a mapping")

        def update_nested_dict(d: dict, overrides: dict) -> None:
            for key, value in overrides.items():
                if isinstance(value, dict) and key in d and isinstance(d[key], dict):
                    update_nested_dict(d[key], value)
                else:
                    d[key] = deepcopy(value)
        
        source = deepcopy(self._source_config)
        update_nested_dict(source, overrides)
        previous = self.config_data
        self.config_data = deepcopy(source)
        try:
            self._parse_config()
            self._validate_config()
        except Exception:
            self.config_data = previous
            if previous:
                self._parse_config()
            raise
        self._source_config = source
    
    def save_config(self, output_path: str) -> None:
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.safe_dump(self._source_config, f, sort_keys=False, allow_unicode=True)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "datasets": {name: asdict(self.get_dataset_config(name)) for name in self.datasets},
            "triggers": asdict(self.triggers),
            "construction": asdict(self.construction),
            "retrieval": asdict(self.retrieval),
            "embeddings": asdict(self.embeddings),
            "nlp": asdict(self.nlp),
            "prompts": self.prompts,
            "output": asdict(self.output),
            "mixture_of_graph": asdict(self.mixture_of_graph),
            "performance": asdict(self.performance),
            "evaluation": asdict(self.evaluation),
        }


    def create_output_directories(self) -> None:
        directories = [
            self.output.base_dir,
            self.output.graphs_dir,
            self.output.cache_dir,
            self.output.graphs_meta_data_dir,
            self.output.results_dir,
            self.output.checkpoints_dir,
            self.output.graphs_processing_dir,
            self.output.chunks_dir,
            self.output.logs_dir,
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)

_config_instance: Optional[ConfigManager] = None

def get_config(config_path: Optional[str] = None, construction_mode="MoGConstruction", retrieval_mode="") -> ConfigManager:
    global _config_instance
    
    if _config_instance is None:
        _config_instance = ConfigManager(config_path, construction_mode, retrieval_mode)
    
    return _config_instance

def reload_config(config_path: Optional[str] = None) -> ConfigManager:
    global _config_instance
    _config_instance = ConfigManager(config_path)
    return _config_instance
