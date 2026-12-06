#!/usr/bin/env python3
"""Command-line interface for PotholeVision."""

import click
from pathlib import Path

from .data.fetch import fetch_datasets_and_weights
from .model.detector import Detector
from .model.verifier import Verifier
from .pipeline import DetectionPipeline


def main():
    """Main entry point for CLI."""
    cli()


@click.group()
@click.version_option()
def cli():
    """PotholeVision: AI-powered pothole detection."""
    pass


@cli.command()
@click.option("--only", multiple=True, help="Fetch only specific items")
def fetch_data(only):
    """Fetch datasets, weights, and models."""
    fetch_datasets_and_weights(only=only)


@cli.command()
@click.option("--data", required=True, help="Path to dataset YAML file")
@click.option("--model", default="yolov8n.pt", help="Pretrained model to start from")
@click.option("--epochs", default=50, help="Number of training epochs")
@click.option("--imgsz", default=640, help="Training image size")
@click.option("--batch", default=16, help="Batch size")
@click.option("--device", default="cpu", help="Device to use (cpu, cuda)")
def train_detector(data, model, epochs, imgsz, batch, device):
    """Train the YOLO detector."""
    detector = Detector(model_path=model)
    detector.train(data, epochs=epochs, imgsz=imgsz, batch=batch, device=device)


@cli.command()
@click.option("--weights", required=True, help="Trained detector weights")
@click.option("--data", required=True, help="Path to dataset YAML file")
@click.option("--split", default="val", help="Dataset split to evaluate")
@click.option("--device", default="cpu", help="Device to use")
def eval_detector(weights, data, split, device):
    """Evaluate the trained detector."""
    detector = Detector(weights_path=weights)
    results = detector.evaluate(data, split=split, device=device)

    click.echo(f"Evaluation Results on {split} set:")
    click.echo(f"  Precision: {results['metrics/precision']:.4f}")
    click.echo(f"  Recall: {results['metrics/recall']:.4f}")
    click.echo(f"  mAP@50: {results['metrics/mAP50']:.4f}")
    click.echo(f"  mAP@50-95: {results['metrics/mAP50-95']:.4f}")


@cli.command()
@click.option("--data", required=True, help="Path to dataset directory")
@click.option("--epochs", default=5, help="Number of training epochs")
@click.option("--device", default="cpu", help="Device to use")
def train_verifier(data, epochs, device):
    """Train the VGG16 verifier."""
    verifier = Verifier()
    verifier.train(data, epochs=epochs, device=device)


@cli.command()
@click.argument("input_path")
@click.option("--detector", required=True, help="Path to detector weights")
@click.option("--verifier", help="Path to verifier weights")
@click.option("--gps", help="Path to GPS track (GPX file)")
@click.option("--start-epoch", type=int, help="Recording start time (Unix epoch)")
@click.option("--out", default="outputs", help="Output directory")
@click.option("--conf", default=0.25, help="Confidence threshold")
def detect(input_path, detector, verifier, gps, start_epoch, out, conf):
    """Run detection on image, video, or folder."""
    pipeline = DetectionPipeline(
        detector_path=detector,
        verifier_path=verifier,
        gps_path=gps,
        start_epoch=start_epoch
    )
    pipeline.run(input_path, output_dir=out, conf=conf)


if __name__ == "__main__":
    cli()