# Item templates

Put a few example crops **per item** (from `collect_items.py`):

```
item_templates/
  banana/
    001.jpg
    002.jpg
  mushroom/
  triple_mushroom/
  green_shell/
  red_shell/
  triple_red_shell/
  bobomb/
  empty/            # dark circle, no item
```

Folder name = label returned by the detector (use snake_case).  
3–8 images per item is enough to start. Prefer clear frames (roulette stopped, not spinning).

WhatsApp HUD crops (`wa_2153_*.jpg`, `wa_2333_*.jpg`) sit next to the older screen-record and Continuity crops. Use in-game HUD circles, not clean icon photos.
