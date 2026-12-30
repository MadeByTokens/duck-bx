# Keep 48 MHz usb_cdc LCs in a single contiguous LC block (no X=8 BRAM column)
# directly beneath USBP/USBN (X9..10/Y33). 2,048 LCs gives ample slack for legalisation.
ctx.createRectangularRegion("usb_region", 9, 17, 24, 32)
n_usb = 0
for name, cell in ctx.cells:
    if name.startswith("usb.") and cell.type == "ICESTORM_LC":
        ctx.constrainCellToRegion(name, "usb_region")
        n_usb += 1
print(f"Floorplan: constrained {n_usb} usb.* LCs to (9,17)-(24,32)")
