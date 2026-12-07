"""Fold a route policy and its reflected logits into one inference actor."""

from math import isfinite

import torch
from torch import nn

from .. import ACTION_SIZES
from .joint_policy import JointPolicy
from ..staged import HOLDS
from .voxel_observation import PROPRIO_WIDTH, VOXEL_SHAPE, VOXEL_WIDTH


def observation_reflection(width):
    """Return the channel permutation and signs for reflection across world x."""
    if width == VOXEL_WIDTH:
        lateral = VOXEL_SHAPE[-1]
        columns = list(range(PROPRIO_WIDTH))
        for start in range(PROPRIO_WIDTH, width, lateral):
            columns.extend(range(start + lateral - 1, start - 1, -1))
        signs = [1] * width
        for index in (0, PROPRIO_WIDTH - 6, PROPRIO_WIDTH - 3):
            signs[index] = -1
        return columns, signs
    if width not in (44, 89, 103, 155, 197, 269):
        raise ValueError("reflection requires a clearance or voxel route layout")
    columns = list(range(width))
    signs = [1] * width
    # Ego lateral motion, target center/bounds, support center/bounds, flight residual/bearing.
    for index in (0, 13, 16, 19, 20, 24, 26, 27, 30, 35):
        signs[index] = -1
    swaps = [(19, 20), (26, 27), (37, 39), (41, 43)]
    if width >= 89:
        # Three local bands, each with a near and a far left/right pair.
        for band in (44, 53, 62):
            swaps.extend(((band + 2, band + 4), (band + 6, band + 8)))
        # Two target-corridor depths, each with three left/right pairs.
        swaps.extend((left, left + 1) for left in (72, 75, 78, 81, 84, 87))
    if width >= 103:
        # The departure's lateral coordinate and the near/far landing-floor samples.
        signs[89] = -1
        swaps.extend(((94, 96), (98, 100)))
    if width >= 155:
        for depth in range(103, 151, 8):
            swaps.extend((depth + left, depth + left + 1) for left in (1, 4, 6))
        swaps.append((153, 154))
    if width >= 197:
        for depth in range(155, 185, 6):
            swaps.extend((depth + left, depth + left + 1) for left in (1, 4))
        swaps.extend((depth + 1, depth + 2) for depth in range(185, 197, 3))
    if width == 269:
        swaps.extend((lane, lane + 1) for lane in range(197, 269, 2))
    for left, right in swaps:
        columns[left], columns[right] = columns[right], columns[left]
    return columns, signs


def action_reflection(actions):
    """Return the partner index of each packet in a mirror-closed vocabulary."""
    if actions.ndim != 2 or actions.shape[1] not in (6, 7) or len(actions) == 0:
        raise ValueError("expected a nonempty vocabulary of Action v7 packets with optional holds")
    sizes = ACTION_SIZES if actions.shape[1] == 6 else (*ACTION_SIZES, len(HOLDS))
    packets = list(map(tuple, actions.tolist()))
    if any(type(value) is not int or not 0 <= value < size
           for packet in packets for value, size in zip(packet, sizes, strict=True)):
        raise ValueError("invalid Action v7 packet in reflection vocabulary")
    by_packet = {packet: label for label, packet in enumerate(packets)}
    if len(by_packet) != len(packets):
        raise ValueError("reflection vocabulary contains duplicate action packets")
    partners = []
    for forward, lateral, jump, sprint, crouch, yaw, *hold in packets:
        partner = (forward, (0, 2, 1)[lateral], jump, sprint, crouch, 6 - yaw, *hold)
        if partner not in by_packet:
            raise ValueError(f"reflection vocabulary is missing mirrored action packet {partner}")
        partners.append(by_packet[partner])
    return partners


@torch.no_grad()
def fold_reflection(source, mirror_weight=.5):
    """Save a weighted sum of original and reflected logits in one actor."""
    if not isfinite(mirror_weight) or not 0. <= mirror_weight <= 1.:
        raise ValueError("mirror weight must be in [0, 1]")
    columns, signs = observation_reflection(source.observation_width)
    partners = action_reflection(source.actions)
    input_layer, hidden_layer, output_layer = source.network[0], source.network[2], source.network[-1]
    device = hidden_layer.weight.device
    dtype = hidden_layer.weight.dtype
    columns = torch.tensor(columns, device=device)
    signs = torch.tensor(signs, device=device, dtype=dtype)
    partners = torch.tensor(partners, device=device)

    actor = JointPolicy(source.observation_width, source.actions.clone(),
                        2 * source.hidden_width, source.temperature,
                        source.residual_blocks, 2 * source.obstacle_branches, voxel_encoder=source.voxel_encoder,
                        voxel_branches=2 * source.voxel_branches if source.voxel_encoder else 1,
                        ).to(device=device, dtype=dtype)
    folded_input, folded_hidden, folded_output = actor.network[0], actor.network[2], actor.network[-1]
    if source.voxel_encoder:
        reflect_voxel_input(input_layer, folded_input, signs[:PROPRIO_WIDTH])
    else:
        mirrored_input = input_layer.weight[:, columns] * signs[columns]
        folded_input.weight.copy_(torch.cat((input_layer.weight, mirrored_input)))
        folded_input.bias.copy_(input_layer.bias.repeat(2))
    if source.obstacle_branches:
        first = folded_input.branches[:source.obstacle_branches]
        second = folded_input.branches[source.obstacle_branches:]
        width = source.hidden_width
        for branch, primary, mirrored in zip(input_layer.branches, first, second, strict=True):
            primary.depth.load_state_dict(branch.depth.state_dict())
            primary.project.weight[:width].copy_(branch.project.weight)
            lanes = columns[branch.start:branch.start + branch.channels] - branch.start
            mirrored.depth.weight.copy_(branch.depth.weight[:, lanes])
            mirrored.depth.bias.copy_(branch.depth.bias)
            mirrored.project.weight[width:].copy_(branch.project.weight)
    duplicate_layer(hidden_layer, folded_hidden)
    for block, folded in zip(source.network[4:-1], actor.network[4:-1], strict=True):
        duplicate_layer(block.expand, folded.expand)
        duplicate_layer(block.project, folded.project)
    direct_weight = 1. - mirror_weight
    folded_output.weight.copy_(torch.cat((output_layer.weight * direct_weight,
                                          output_layer.weight[partners] * mirror_weight), dim=1))
    folded_output.bias.copy_(output_layer.bias * direct_weight + output_layer.bias[partners] * mirror_weight)
    return actor.eval()


def reflect_voxel_input(source, folded, proprio_signs):
    branches = len(source.branches)
    for branch, primary, mirrored in zip(source.branches, folded.branches[:branches],
                                        folded.branches[branches:], strict=True):
        primary.load_state_dict(branch.state_dict())
        mirrored.load_state_dict(branch.state_dict())
        for conv in mirrored.spatial:
            if isinstance(conv, nn.Conv2d):
                conv.weight.copy_(conv.weight.flip(-1))
        mirrored.proprio.weight.mul_(proprio_signs)
        spatial = mirrored.fuse.weight[:, mirrored.proprio.out_features:].unflatten(-1, branch.spatial_shape)
        spatial.copy_(spatial.flip(-1))


def duplicate_layer(source, destination):
    destination.weight.copy_(torch.block_diag(source.weight, source.weight))
    destination.bias.copy_(source.bias.repeat(2))
