This guide is created to walk you through the installation process of all the required software needed to execute inference of deep neural networks using a ZedBoard FPSoC.

The guide is divided in two main parts, which includes the installation of the Vivado SDK and the configuring of a simple PetaLinux project that can be booted from the board with a SD card. It is important to note that the versions for PetaLinux and Vivado SDK should be the same. We will be working with version 2019.2 in this guide.

Table of Contents
-----------------
- [Vivado SDK](#vivado-sdk)
   - [Vivado Design Suite and Vitis IDE Installation](#vivado-design-suite-and-vitis-ide-installation)
   - [Xilinx Runtime XRT Installation](#xilinx-runtime-xrt-installation)
     - [Source XRT](#source-xrt)
   - [Embedded Platform Installation](#embedded-platform-installation)
- [PetaLinux](#petalinux)
  - [Installation](#installation)
  - [Configuration](#configuration)
    - [Bash or Dash](#bash-or-dash)
    - [Source PetaLinux Tools](#source-petalinux-tools)
    - [Creating a Project with the Board Support Package](#creating-a-project-with-the-board-support-package)
    - [Hardware Configuration](#hardware-configuration)
    - [Importing Hardware Configuration](#importing-hardware-configuration)
    - [Build a system image](#build-a-system-image)
    - [Generate the boot image](#generate-the-boot-image)
    - [Create the SD card partitions](#create-the-sd-card-partitions)
    - [Configure PetaLinux to boot with SD card](#configure-petalinux-to-boot-with-sd-card)
    - [Boot PetaLinux image on Hardware with an SD card](#boot-petalinux-image-on-hardware-with-an-sd-card)
    - [Configure IP to connect to the board through SSH](#configure-ip-to-connect-to-the-board-through-ssh)
    - [Add libraries to PetaLinux image](#add-libraries-to-petalinux-image)
  - [Connect to the board](#connect-to-the-board)
    - [UART connection](#uart-connection)
    - [SSH connection](#ssh-connection)
    - [Copy a file to the board with SSH](#copy-a-file-to-the-board-with-ssh)