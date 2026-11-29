"""Jivaka corpus data-acquisition CLI. Run with: python fetch.py <command>."""

from collections import Counter
from typing import Optional

import httpx
import typer
from rich.console import Console
from rich.table import Table

from jivaka_corpus_fetch import control
from jivaka_corpus_fetch.downloader import ARCHIVE_ROOT, DownloadPaused, already_verified, fetch_one, skip_row
from jivaka_corpus_fetch.manifest import read_manifest, write_manifest
from jivaka_corpus_fetch.registry import filter_entries, load_registry
from jivaka_corpus_fetch.report import write_report

app = typer.Typer(help="Jivaka corpus data-acquisition CLI")
console = Console()


@app.command()
def run(
    category: Optional[str] = typer.Option(None, help="vocabulary | corpus | patient-record"),
    license_class: Optional[str] = typer.Option(None, "--license-class", help="green | amber | red"),
    names: Optional[str] = typer.Option(None, help="Comma-separated registry entry names to restrict to"),
    limit: Optional[int] = typer.Option(None, help="Only process the first N matching entries"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the plan, touch no network/disk"),
) -> None:
    """Fetch sources from the registry, skipping anything not fetchable.

    Ctrl+C (or `fetch.py pause` from another shell) pauses after the current
    chunk; `fetch.py resume` continues where it stopped."""
    _run(dict(category=category, license_class=license_class, names=names, limit=limit), dry_run=dry_run)


@app.command()
def pause() -> None:
    """Ask a running `fetch.py run` to pause after its current chunk."""
    pid = control.active_run_pid()
    if pid is None:
        console.print("No fetch run is active - nothing to pause.")
        raise typer.Exit(code=1)
    control.PAUSE_FLAG_PATH.touch()
    console.print(f"Pause requested for run pid {pid}. Continue later with: python fetch.py resume")


@app.command()
def resume() -> None:
    """Continue a paused run with the same filters it was started with."""
    if control.active_run_pid() is not None:
        console.print("A fetch run is already active.")
        raise typer.Exit(code=1)
    state = control.load_state()
    if state is None:
        console.print("No paused run found. Start one with: python fetch.py run")
        raise typer.Exit(code=1)
    console.print(f"Resuming run paused at {state['paused_at']} (on {state.get('paused_on') or '-'})")
    _run(state["filters"], dry_run=False)


@app.command()
def status() -> None:
    """Show whether a run is active or paused, plus manifest and partial-download totals."""
    pid = control.active_run_pid()
    state = control.load_state()
    if pid is not None:
        console.print(f"[green]Running[/green] (pid {pid})")
    elif state is not None:
        filters = {k: v for k, v in state["filters"].items() if v is not None} or "all entries"
        console.print(f"[yellow]Paused[/yellow] at {state['paused_at']} on {state.get('paused_on') or '-'}; filters: {filters}")
    else:
        console.print("Idle - no active or paused run.")

    counts = Counter(row.status for row in read_manifest().values())
    if counts:
        console.print("Manifest: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    parts = sorted(ARCHIVE_ROOT.rglob("*.part")) if ARCHIVE_ROOT.exists() else []
    for part in parts:
        console.print(f"  partial: {part.relative_to(ARCHIVE_ROOT)} ({part.stat().st_size:,} bytes)")


def _run(filters: dict, dry_run: bool) -> None:
    entries = filter_entries(load_registry(), category=filters["category"], license_class=filters["license_class"])
    if filters["names"]:
        wanted = {n.strip() for n in filters["names"].split(",")}
        entries = [e for e in entries if e.name in wanted]
    if filters["limit"] is not None:
        entries = entries[: filters["limit"]]

    if dry_run:
        table = Table(title=f"Dry run: {len(entries)} entries")
        table.add_column("name")
        table.add_column("category")
        table.add_column("license")
        table.add_column("fetchable")
        for e in entries:
            table.add_row(e.name, e.category, e.license_class, "yes" if e.fetchable else "no")
        console.print(table)
        return

    if control.active_run_pid() is not None:
        console.print("Another fetch run is already active - pause it or wait for it to finish.")
        raise typer.Exit(code=1)

    pauser = control.PauseController()
    pauser.clear_flag()  # a leftover flag from an earlier run must not pause this one
    pauser.install_signal_handlers()
    control.write_pid()

    rows = read_manifest()
    client = httpx.Client(timeout=120.0)

    fetched = skipped = reused = failed = 0
    paused_on: Optional[str] = None
    try:
        for entry in entries:
            if pauser.should_pause():
                paused_on = entry.name
                break

            if not entry.fetchable:
                rows[entry.name] = skip_row(entry)
                skipped += 1
                console.print(f"[yellow]SKIP[/yellow] {entry.name}: {entry.skip_reason}")
                continue

            if already_verified(entry, rows.get(entry.name)):
                reused += 1
                console.print(f"[dim]OK (cached)[/dim] {entry.name}")
                continue

            console.print(f"[dim]...[/dim] {entry.name}")
            try:
                row = fetch_one(entry, client, should_pause=pauser.should_pause)
            except DownloadPaused:
                paused_on = entry.name
                break
            rows[entry.name] = row
            # Saved per entry so a hard kill loses at most the file in flight.
            write_manifest(rows)
            if row.status == "OK":
                fetched += 1
                console.print(f"[green]OK[/green] {entry.name} ({row.bytes} bytes)")
            else:
                failed += 1
                console.print(f"[red]{row.status}[/red] {entry.name}: {row.notes}")
    finally:
        client.close()
        write_manifest(rows)
        write_report(rows)
        pauser.clear_flag()
        control.clear_pid()

    summary = f"fetched={fetched} reused={reused} skipped={skipped} failed={failed}"
    if paused_on is not None:
        control.save_state(filters, paused_on)
        console.print(f"\n[bold yellow]Paused[/bold yellow] on {paused_on}. {summary}")
        console.print("Continue with: python fetch.py resume")
        return

    saved = control.load_state()
    if saved is not None and saved["filters"] == filters:
        control.clear_state()  # a different, narrower run must not discard a paused one
    console.print(f"\n[bold]Done.[/bold] {summary}")
    console.print("See skip-report.md for anything that needs manual follow-up.")


@app.command()
def report() -> None:
    """Regenerate skip-report.md from the existing manifest without fetching anything."""
    rows = read_manifest()
    write_report(rows)
    console.print(f"Wrote skip-report.md from {len(rows)} manifest row(s).")


if __name__ == "__main__":
    app()
