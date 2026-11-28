import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from src.data.catalog import (
    build_item_catalog,
    build_pair_contexts,
    build_user_contexts,
    popularity_weights,
)
from src.models.two_tower import TwoTowerModel


class PairDataset(Dataset):
    def __init__(self, contexts):
        self.user = torch.from_numpy(contexts.user_idx)
        self.item = torch.from_numpy(contexts.item_idx)
        self.recent_genre = torch.from_numpy(contexts.recent_genre)
        self.recent_year = torch.from_numpy(contexts.recent_year)
        self.recent_items = torch.from_numpy(contexts.recent_items)
        self.recent_mask = torch.from_numpy(contexts.recent_mask)

    def __len__(self):
        return int(self.user.shape[0])

    def __getitem__(self, idx):
        return (
            self.user[idx],
            self.item[idx],
            self.recent_genre[idx],
            self.recent_year[idx],
            self.recent_items[idx],
            self.recent_mask[idx],
        )


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sample_popularity_negatives(item_ids: torch.Tensor, weights: torch.Tensor, num_negatives: int) -> torch.Tensor:
    """Draw item ids with probability proportional to train popularity.

    A draw that collides with the positive is replaced by (id + 1) % num_items.
    These are popularity-sampled negatives, not mined hard negatives.
    """
    num_items = int(weights.shape[0])
    sampled_ids = torch.multinomial(weights, item_ids.shape[0] * num_negatives, replacement=True)
    sampled_ids = sampled_ids.view(item_ids.shape[0], num_negatives)
    collision = sampled_ids == item_ids.unsqueeze(1)
    if collision.any() and num_items > 1:
        sampled_ids = torch.where(collision, (sampled_ids + 1) % num_items, sampled_ids)
    return sampled_ids


def train_two_tower(config: dict, train_df, movies_df, user2idx: dict, item2idx: dict, save_dir: Path) -> TwoTowerModel:
    set_seed(config.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Обучение на устройстве: {device}")

    catalog = build_item_catalog(movies_df, item2idx, train_df)
    recent_k = int(config.get("recent_k", 10))
    num_sampled = int(config.get("popularity_negatives", config.get("hard_negatives", 8)))
    contexts = build_pair_contexts(train_df, user2idx, item2idx, catalog, recent_k)
    print(
        f"Жанров: {len(catalog.genres)}, пар: {len(contexts.user_idx)}, "
        f"recent_k={recent_k}, popularity_negatives={num_sampled}"
    )

    dataset = PairDataset(contexts)
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        drop_last=len(dataset) > config["batch_size"],
        num_workers=0,
    )
    model = TwoTowerModel(
        num_users=len(user2idx),
        num_items=len(item2idx),
        emb_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        output_dim=config["output_dim"],
        num_genres=len(catalog.genres),
    ).to(device)
    model.item_genre.copy_(torch.as_tensor(catalog.item_genre, device=device))
    model.item_year.copy_(torch.as_tensor(catalog.item_year, device=device))
    popularity = torch.as_tensor(popularity_weights(train_df, item2idx), device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])

    model.train()
    for epoch in range(config["epochs"]):
        total_loss = 0.0
        for batch in loader:
            batch = tuple(tensor.to(device) for tensor in batch)
            user_ids, item_ids, recent_genre, recent_year, recent_items, recent_mask = batch
            optimizer.zero_grad()
            user_embs = model.encode_users(user_ids, recent_genre, recent_year, recent_items, recent_mask)
            item_embs = model.encode_items(item_ids)
            sampled_ids = _sample_popularity_negatives(item_ids, popularity, num_sampled)
            sampled_embs = model.encode_items(sampled_ids.reshape(-1)).view(item_ids.shape[0], num_sampled, -1)
            loss = model.compute_loss(user_embs, item_embs, config["temperature"], sampled_embs)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        print(f"Epoch [{epoch + 1}/{config['epochs']}], Loss: {total_loss / len(loader):.4f}")

    save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_dir / "two_tower.pth")
    print(f"Модель сохранена в {save_dir / 'two_tower.pth'}")
    model.catalog = catalog
    model.recent_k = recent_k
    return model


def export_normalized_index(
    model: TwoTowerModel,
    train_df,
    user2idx: dict,
    item2idx: dict,
    config: dict,
    models_dir: Path | None = None,
    indexes_dir: Path | None = None,
) -> None:
    """Write L2-normalized two-tower vectors and the FAISS index the service searches."""
    from src.config import get_pipeline_paths
    from src.retrieval.index import FAISSIndex

    if models_dir is None or indexes_dir is None:
        paths = get_pipeline_paths()
        models_dir = models_dir or paths.models_dir
        indexes_dir = indexes_dir or paths.indexes_dir

    device = next(model.parameters()).device
    model.eval()
    recent_k = int(getattr(model, "recent_k", config.get("recent_k", 10)))
    catalog = model.catalog
    users = build_user_contexts(train_df, user2idx, item2idx, catalog, recent_k)
    with torch.no_grad():
        item_ids = torch.arange(len(item2idx), device=device)
        item_embs = model.encode_items(item_ids).cpu().numpy()
        user_ids = torch.arange(len(user2idx), device=device)
        user_embs = model.encode_users(
            user_ids,
            torch.as_tensor(users.recent_genre, device=device),
            torch.as_tensor(users.recent_year, device=device),
            torch.as_tensor(users.recent_items, device=device),
            torch.as_tensor(users.recent_mask, device=device),
        ).cpu().numpy()

    item_norms = np.linalg.norm(item_embs, axis=1)
    user_norms = np.linalg.norm(user_embs, axis=1)
    print(f"Нормы эмбеддингов: item {item_norms.mean():.4f}, user {user_norms.mean():.4f}")
    models_dir.mkdir(parents=True, exist_ok=True)
    np.save(models_dir / "item_embeddings.npy", item_embs)
    np.save(models_dir / "user_embeddings.npy", user_embs)
    index = FAISSIndex(embedding_dim=item_embs.shape[1])
    index.build(item_embs)
    index_path = indexes_dir / "faiss_index.index"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index.save(index_path)
    print(f"Индекс сохранен в {index_path}")
    return user_embs, item_embs


def report_test_recall(train_df, test_df, user2idx, item2idx, user_embs, index_path: Path | None = None) -> None:
    from src.config import get_pipeline_paths
    from src.retrieval.candidates import unseen_candidates
    from src.retrieval.index import FAISSIndex

    index_path = index_path or get_pipeline_paths().faiss_index_path
    index = FAISSIndex.load(index_path)
    idx2item = {value: key for key, value in item2idx.items()}
    history = {int(user_id): set(map(int, item_ids)) for user_id, item_ids in train_df.groupby("user_id")["item_id"]}
    positives = test_df[test_df["rating"] >= 4]
    hits = {10: 0, 200: 0}
    counted = 0
    for row in positives.itertuples(index=False):
        user_id, item_id = int(row.user_id), int(row.item_id)
        if user_id not in user2idx or item_id not in item2idx:
            continue
        counted += 1
        query = user_embs[user2idx[user_id] : user2idx[user_id] + 1]
        candidates = unseen_candidates(query, index, idx2item, history.get(user_id, set()), 200)
        if item_id in candidates:
            rank = candidates.index(item_id)
            if rank < 10:
                hits[10] += 1
            hits[200] += 1
    if counted == 0:
        print("Test recall: нет позитивов")
        return
    print(
        f"Test recall@10 {hits[10] / counted:.4f} ({hits[10]}/{counted}), "
        f"recall@200 {hits[200] / counted:.4f} ({hits[200]}/{counted})"
    )


def main(argv: list[str] | None = None) -> None:
    import argparse

    from src.config import get_pipeline_paths
    from src.data.preprocessing import (
        create_id_mappings,
        load_movies,
        load_ratings,
        temporal_split,
    )

    parser = argparse.ArgumentParser(description="Train the two-tower retrieval branch.")
    parser.add_argument("--pipeline-config", default=None)
    parser.add_argument("--config", default=None, help="Model config YAML")
    parser.add_argument("--data-dir", default=None, help="Raw MovieLens-1M directory")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--index-dir", default=None)
    args = parser.parse_args(argv)

    paths = get_pipeline_paths(args.pipeline_config)
    data_dir = Path(args.data_dir) if args.data_dir else paths.raw_data_dir
    models_dir = Path(args.model_dir) if args.model_dir else paths.models_dir
    indexes_dir = Path(args.index_dir) if args.index_dir else paths.indexes_dir
    model_config_path = Path(args.config) if args.config else paths.model_config_path

    with model_config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)["two_tower"]

    ratings = load_ratings(data_dir)
    movies = load_movies(data_dir)
    train_df, _val_df, test_df = temporal_split(ratings)
    user2idx, item2idx = create_id_mappings(train_df)
    model = train_two_tower(config, train_df, movies, user2idx, item2idx, models_dir)
    print("Генерация нормированных эмбеддингов...")
    user_embs, _item_embs = export_normalized_index(
        model, train_df, user2idx, item2idx, config, models_dir, indexes_dir
    )
    report_test_recall(train_df, test_df, user2idx, item2idx, user_embs, indexes_dir / "faiss_index.index")


if __name__ == "__main__":
    main()
