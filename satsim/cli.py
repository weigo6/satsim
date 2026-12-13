from __future__ import division, print_function, absolute_import

import sys
import os
import logging
import multiprocessing
from satsim import __version__

import click

logger = logging.getLogger(__name__)


def _simulation_mode(ssp):
    """Return the single simulator selected by a root configuration."""
    if not isinstance(ssp, dict):
        raise click.ClickException('Configuration root must be an object.')
    modes = [key for key in ('fpa', 'radar', 'passive_rf') if key in ssp]
    if len(modes) != 1:
        raise click.ClickException(
            'Configuration must contain exactly one of fpa, radar, or passive_rf.'
        )
    return modes[0]


@click.group(invoke_without_command=True)
@click.version_option(version=__version__, prog_name='SatSim')
@click.option('-d', '--debug', default='WARNING', show_default=True, help='Set the logging level. [DEBUG,INFO,WARNING,ERROR,OFF]')
@click.pass_context
def main(ctx, debug):
    """ Command line interface (CLI) for SatSim.
    """

    logging.basicConfig(format='%(asctime)s %(name)-20s %(levelname)-8s %(message)s')
    if debug == 'OFF':
        logging.getLogger().propagate = False
    elif debug == 'DEBUG':
        numba_logger = logging.getLogger('numba')
        numba_logger.setLevel(logging.WARNING)
        logging.getLogger().setLevel(logging.DEBUG)
    elif debug == 'INFO':
        logging.getLogger().setLevel(logging.INFO)
    elif debug == 'ERROR':
        logging.getLogger().setLevel(logging.ERROR)
    else:
        logging.getLogger().setLevel(logging.WARNING)

    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())

    return 0


@main.command()
@click.pass_context
def version(ctx):
    from satsim import __version__
    print(__version__)
    return 0


@main.command(help='Run simulation from configuration file (auto-detects passive RF, RADAR, or EO).')
@click.option('-d', '--device', default='auto', type=str, help='auto, cpu, cuda:0 or comma-separated GPU indices')
@click.option('-r', '--memory', default=None, type=int, help='GPU maximum memory limit in megabytes per process.')
@click.option('-j', '--jobs', default=1, type=click.IntRange(min=1), help='Allow N jobs at once per GPU device.')
@click.option('-m', '--mode', default='eager', help='Mode to run PyTorch backend. eager or dataset. (only eager is supported)')
@click.option('-o', '--output_dir', default='./', help='Output directory to save files.')
@click.option('-i', '--output_intermediate', is_flag=True, help='Output intermediate images as pickle files.')
@click.argument('config_file', required=True)
@click.pass_context
def run(ctx, device, memory, jobs, mode, output_dir, config_file, output_intermediate):

    device = [d.strip() for d in device.split(',')]
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    from satsim import load_yaml, load_json, __version__

    logger.info('SatSim version {}.'.format(__version__))

    ssp = {}
    config_file_lower = config_file.lower()
    if config_file_lower.endswith(('.yml', '.yaml')):
        logger.info('Loading yaml file: {}.'.format(config_file))
        ssp = load_yaml(config_file)

    elif config_file_lower.endswith('.json'):
        logger.info('Loading json file: {}.'.format(config_file))
        ssp = load_json(config_file)

    else:
        raise click.ClickException(
            'File type unknown. Config file must be .json, .yml, or .yaml.'
        )

    simulation_mode = _simulation_mode(ssp)

    # Analytical modes are dispatched before initializing the EO backend.
    if simulation_mode == 'radar':
        from satsim.radar import simulate_from_file
        logger.info('Detected radar configuration. Dispatching to radar simulator.')
        out_dir = simulate_from_file(config_file, output_dir)
        logger.info('Saved radar observations to: {}'.format(out_dir))
        return 0

    if simulation_mode == 'passive_rf':
        from satsim.passive_rf import simulate_from_file
        logger.info('Detected passive RF configuration. Dispatching to passive RF simulator.')
        out_dir = simulate_from_file(config_file, output_dir)
        logger.info('Saved passive RF observations to: {}'.format(out_dir))
        return 0

    # Otherwise, run EO/optical pipeline as before
    logger.info('Running PyTorch backend in {} mode.'.format(mode))
    if mode != 'eager':
        raise click.ClickException('Only eager mode is supported.')
    from satsim import gen_multi
    samples = ssp['sim'].get('samples', 1)
    if samples < 1:
        raise click.ClickException('sim.samples must be positive.')
    workers = (device * jobs)[:samples]
    count, extra = divmod(samples, len(workers))
    args = []
    for i, selected in enumerate(workers):
        sim = dict(ssp['sim'], samples=count + int(i < extra))
        args.append((dict(ssp, sim=sim), True, output_dir, os.path.dirname(config_file),
                     selected, memory, i, output_intermediate))
    if len(args) == 1:
        gen_multi(*args[0])
    else:
        with multiprocessing.get_context('spawn').Pool(processes=len(args)) as pool:
            pool.starmap(gen_multi, args)


if __name__ == "__main__":
    sys.exit(main())  # pragma: no cover
