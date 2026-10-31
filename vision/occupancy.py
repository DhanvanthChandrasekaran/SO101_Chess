"""Decides which of the 64 squares have a piece on them: by comparing with a photo of the empty board, and by
looking for the painted piece tops (white or orange)."""
import cv2
import numpy as np


def square_difference_scores(top_down: np.ndarray, empty_board_top_down: np.ndarray,
                             vision_settings: dict) -> np.ndarray:
    """Return an 8x8 grid of numbers: how different each square's centre looks from the empty board.

    Bigger means more likely to hold a piece. Row 0 is rank 1. Raises ValueError if the two pictures differ in size.
    """
    if top_down.shape != empty_board_top_down.shape:
        raise ValueError(f"Board picture is {top_down.shape} but the empty-board picture is {empty_board_top_down.shape}.")
    # Outdoors the light changes after the empty-board photo is taken, so first scale each colour of the picture
    # so its middle value matches the empty board's (one brightness factor per colour for the whole board).
    empty = empty_board_top_down.astype(np.float32)
    middle_now = np.maximum(np.median(top_down.reshape(-1, 3), axis=0), 1)
    matched = np.clip(top_down.astype(np.float32) * (np.median(empty.reshape(-1, 3), axis=0) / middle_now), 0, 255)
    # Pieces are the same browns and tans as the squares, so instead of looking for a piece colour we look for
    # any change from the empty board: colour distance per pixel, averaged over a patch.
    colour_change = np.linalg.norm(matched - empty, axis=2)

    square_px = top_down.shape[0] / 8
    half_patch_px = vision_settings["patch_frac"] * square_px / 2
    scores = np.zeros((8, 8), np.float32)
    for rank_index in range(8):
        for file_index in range(8):
            # Only the centre patch is used: tall pieces lean outward in the photo and can spill onto neighbours.
            centre_u = (file_index + 0.5) * square_px
            centre_v = (7 - rank_index + 0.5) * square_px  # rank 1 is at the bottom of the picture
            patch = colour_change[round(centre_v - half_patch_px):round(centre_v + half_patch_px),
                                  round(centre_u - half_patch_px):round(centre_u + half_patch_px)]
            scores[rank_index, file_index] = patch.mean()
    return scores


def cap_pixels(top_down: np.ndarray, empty_board_top_down: np.ndarray, vision_settings: dict) -> np.ndarray:
    """Return a True/False picture the size of the board picture: True where a pixel looks like a painted piece top.

    Raises ValueError if the two pictures differ in size.
    """
    if top_down.shape != empty_board_top_down.shape:
        raise ValueError(f"Board picture is {top_down.shape} but the empty-board picture is {empty_board_top_down.shape}.")
    hsv = cv2.cvtColor(top_down, cv2.COLOR_BGR2HSV)
    hue, saturation, brightness = [channel.astype(np.int32) for channel in cv2.split(hsv)]
    orange, white = vision_settings["cap_colours"]["orange"], vision_settings["cap_colours"]["white"]
    is_orange = (hue <= orange["hue_max"]) & (saturation >= orange["saturation_min"]) & (brightness >= orange["value_min"])
    # The light squares are nearly white too, and get brighter in sun. A white top is a small bright spot on dark
    # wood, so a white pixel must be much brighter than its surroundings within a spot about this size ("top-hat":
    # the brightness minus what is left after removing bright spots smaller than the disk). Whole squares are bigger.
    spot_px = int(round(white["spot_size_frac"] * top_down.shape[0] / 8)) | 1  # odd size, so the disk has a centre
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (spot_px, spot_px))
    brighter_than_surroundings = cv2.morphologyEx(hsv[:, :, 2], cv2.MORPH_TOPHAT, disk).astype(np.int32)
    is_white = ((saturation <= white["saturation_max"]) & (brightness >= white["value_min"])
                & (brighter_than_surroundings >= white["spot_brighter_min"]))
    return is_orange | is_white


def cap_scores(top_down: np.ndarray, empty_board_top_down: np.ndarray, vision_settings: dict) -> np.ndarray:
    """Return an 8x8 grid: the percent (0-100) of each square's centre patch that looks like a painted piece top.

    Row 0 is rank 1. Raises ValueError if the two pictures differ in size.
    """
    is_cap = cap_pixels(top_down, empty_board_top_down, vision_settings)
    square_px = top_down.shape[0] / 8
    # A bigger patch than the difference score's: tall pieces lean outward, so their tops sit off the centre.
    half_patch_px = vision_settings["cap_patch_frac"] * square_px / 2
    scores = np.zeros((8, 8), np.float32)
    for rank_index in range(8):
        for file_index in range(8):
            centre_u = (file_index + 0.5) * square_px
            centre_v = (7 - rank_index + 0.5) * square_px  # rank 1 is at the bottom of the picture
            patch = is_cap[round(centre_v - half_patch_px):round(centre_v + half_patch_px),
                           round(centre_u - half_patch_px):round(centre_u + half_patch_px)]
            scores[rank_index, file_index] = 100 * patch.mean()
    return scores


def occupied_squares(difference_scores: np.ndarray, cap_scores: np.ndarray | None, vision_settings: dict) -> np.ndarray:
    """Return an 8x8 grid of True/False: True where the difference score is above the threshold, or where enough of
    the square looks like a painted piece top. With cap_scores None only the difference score is used.

    Raises ValueError while a needed threshold is still unset in config/vision.yaml.
    """
    if vision_settings.get("threshold") is None:
        raise ValueError("Set threshold in config/vision.yaml (tune it with tools/vision_live.py first).")
    occupied = difference_scores > vision_settings["threshold"]
    if cap_scores is not None:
        if vision_settings.get("cap_threshold") is None:
            raise ValueError("Set cap_threshold in config/vision.yaml (or cap_detection: false).")
        occupied = occupied | (cap_scores >= vision_settings["cap_threshold"])
    return occupied
